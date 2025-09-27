from flask import Flask, render_template, request, jsonify
import json
import re
import os
import base64
from datetime import datetime
import logging
from werkzeug.utils import secure_filename
import uuid
import requests
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import pickle
from collections import deque
import time

app = Flask(__name__)

UPLOAD_FOLDER = 'static/uploads'
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif', 'webp'}
MAX_CONTENT_LENGTH = 16 * 1024 * 1024  

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = MAX_CONTENT_LENGTH

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

with open("data.json", "r", encoding="utf-8") as f:
    DATA = json.load(f)

try:
    with open("data.txt", "r", encoding="utf-8") as f:
        BACKUP_DATA = f.read()
except FileNotFoundError:
    BACKUP_DATA = "Dữ liệu backup không có sẵn."
    logger.warning("data.txt not found!")

def format_image_path(image_name):
    """Convert image name to full static path - Handle all duplicates"""
    if not image_name or image_name == "null" or image_name is None:
        return None
    
    clean_path = image_name
    prefixes_to_remove = ['/static/', 'static/', '/static/images/', 'static/images/', 'images/']
    for prefix in prefixes_to_remove:
        if clean_path.startswith(prefix):
            clean_path = clean_path[len(prefix):]
            break
    return f"/static/images/{clean_path}"

def format_procedure_steps(procedure_data):
    """Format procedure steps with proper image paths"""
    steps = []
    steps.append({
        "step_number": 0,
        "text": f" {procedure_data.get('title', 'Thủ tục')}\n\n Mô tả:\n{procedure_data.get('description', 'Không có mô tả')}\n\n Các bước thực hiện:",
        "image": None
    })
    
    procedure_steps = procedure_data.get('steps', [])
    for i, step in enumerate(procedure_steps):
        step_data = {
            "step_number": i + 1,
            "text": "",
            "image": None
        }
        
        if isinstance(step, dict):
            step_data["text"] = step.get('text', f'Bước {i + 1}')
            step_data["image"] = format_image_path(step.get('image'))
        else:
            step_data["text"] = str(step)
        
        steps.append(step_data)
    
    if procedure_data.get('note'):
        steps.append({
            "step_number": len(procedure_steps) + 1,
            "text": f" Ghi chú: {procedure_data['note']}",
            "image": None
        })
    
    return steps

def save_uploaded_image(file):
    if file and allowed_file(file.filename):
        filename = secure_filename(file.filename)
        unique_filename = f"{uuid.uuid4().hex}_{filename}"
        file_path = os.path.join(app.config['UPLOAD_FOLDER'], unique_filename)
        try:
            file.save(file_path)
            return f"static/uploads/{unique_filename}"
        except Exception as e:
            logger.error(f"Error saving file: {str(e)}")
            return None
    return None
#### key json
class SentimentAnalyzer:
    """Phân tích cảm xúc nâng cao cho tiếng Việt"""
    def __init__(self):
        self.sentiment_keywords = {
            'urgent': ['gấp', 'nhanh', 'khẩn cấp', 'cần gấp', 'hạn chót', 'deadline', 'sớm', 'ngay'],
            'frustrated': ['bực xúc', 'tức giận', 'khó chịu', 'phiền', 'mất thời gian', 'chán', 'khó'],
            'confused': ['không hiểu', 'bối rối', 'khó hiểu', 'rối rắm', 'phức tạp', 'chưa rõ', 'làm sao'],
            'worried': ['lo lắng', 'quan tâm', 'sợ', 'băn khoăn', 'không chắc', 'e ngại', 'lo'],
            'satisfied': ['hài lòng', 'tốt', 'cảm ơn', 'được', 'ok', 'hay', 'giỏi']
        }
    
    def analyze_sentiment(self, text):
        """Phân tích cảm xúc từ text"""
        text_lower = text.lower()
        scores = {sentiment: 0 for sentiment in self.sentiment_keywords}
        
        for sentiment, keywords in self.sentiment_keywords.items():
            for keyword in keywords:
                if keyword in text_lower:
                    scores[sentiment] += 1
        
        max_sentiment = max(scores.items(), key=lambda x: x[1])
        
        return {
            'dominant_sentiment': max_sentiment[0] if max_sentiment[1] > 0 else 'neutral',
            'confidence': min(max_sentiment[1] / 3, 1.0),
            'all_scores': scores
        }
    
    def get_adaptive_response_tone(self, sentiment):
        """Thay đổi tone dựa trên cảm xúc"""
        tone_mapping = {
            'urgent': 'Tôi hiểu bạn cần xử lý gấp. Để hỗ trợ nhanh nhất:',
            'frustrated': 'Tôi hiểu bạn đang gặp khó khăn. Hãy để tôi giúp bạn giải quyết:',
            'confused': 'Đừng lo, tôi sẽ hướng dẫn bạn từng bước một cách đơn giản:',
            'worried': 'Tôi sẽ giúp bạn làm rõ mọi thứ để bạn yên tâm:',
            'satisfied': 'Tuyệt vời! Tôi sẵn sàng hỗ trợ thêm:',
            'neutral': 'Tôi sẽ hỗ trợ bạn:'
        }
        return tone_mapping.get(sentiment, tone_mapping['neutral'])

class VectorProcedureAnalyzer:
    """Vector Database & RAG với Semantic Search"""
    def __init__(self):
        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 3),
            max_features=5000,
            stop_words=None
        )
        self.procedure_vectors = None
        self.procedure_texts = []
        self.procedure_keys = []
        self.chat_history = deque(maxlen=50)
        self.sentiment_analyzer = SentimentAnalyzer()
        self.vietnamese_stop_words = {
            'tôi', 'bạn', 'anh', 'chị', 'em', 'của', 'và', 'có', 'là', 'được', 
            'này', 'đó', 'những', 'các', 'một', 'cho', 'với', 'từ', 'trong', 
            'về', 'như', 'để', 'khi', 'nào', 'gì', 'sao', 'ai', 'đâu'
        }
        
        self._build_vector_database()
    
    def _clean_text(self, text):
        """Làm sạch và chuẩn hóa text tiếng Việt"""
        if not text:
            return ""
        
        text = text.lower().strip()
        text = re.sub(r'[^\w\s]', ' ', text)
        text = re.sub(r'\s+', ' ', text)
        
        words = text.split()
        words = [word for word in words if word not in self.vietnamese_stop_words]
        
        return ' '.join(words)
    
    def _build_vector_database(self):
        """Xây dựng vector database từ procedures"""
        try:
            procedures = DATA.get('procedures', [])
            
            for i, procedure in enumerate(procedures):
                searchable_text = ""
                
                if 'title' in procedure:
                    searchable_text += procedure['title'] + " "
                
                if 'description' in procedure:
                    searchable_text += procedure['description'] + " "
                
                if 'steps' in procedure:
                    for step in procedure['steps']:
                        if isinstance(step, dict) and 'text' in step:
                            searchable_text += step['text'] + " "
                        elif isinstance(step, str):
                            searchable_text += step + " "
                
                cleaned_text = self._clean_text(searchable_text)
                self.procedure_texts.append(cleaned_text)
                self.procedure_keys.append(f"procedure_{i}")
            
            if self.procedure_texts:
                self.procedure_vectors = self.vectorizer.fit_transform(self.procedure_texts)
                logger.info(f"Built vector database with {len(self.procedure_texts)} procedures")
            else:
                logger.warning("No procedures found to build vector database")
                
        except Exception as e:
            logger.error(f"Error building vector database: {str(e)}")
    
    def semantic_search(self, query, top_k=5):
        """Semantic search với cosine similarity - Trả về nhiều kết quả"""
        try:
            if self.procedure_vectors is None or len(self.procedure_texts) == 0:
                return []
            
            cleaned_query = self._clean_text(query)
            if not cleaned_query:
                return []
                
            query_vector = self.vectorizer.transform([cleaned_query])
            
            similarities = cosine_similarity(query_vector, self.procedure_vectors).flatten()
            top_indices = np.argsort(similarities)[::-1][:top_k]
            
            results = []
            for idx in top_indices:
                if similarities[idx] > 0.15:  # Threshold
                    results.append({
                        'procedure_index': int(idx),
                        'similarity': float(similarities[idx]),
                        'confidence_score': min(float(similarities[idx]) * 100, 100)
                    })
            
            return results
            
        except Exception as e:
            logger.error(f"Error in semantic search: {str(e)}")
            return []
    
    def hybrid_matching(self, user_message):
        """Kết hợp keyword + vector search - Enhanced để trả về nhiều kết quả"""
        vector_results = self.semantic_search(user_message, top_k=5)
        keyword_results = []
        user_lower = user_message.lower()
        procedures = DATA.get('procedures', [])
        
        for i, procedure in enumerate(procedures):
            title = procedure.get('title', '').lower()
            desc = procedure.get('description', '').lower()
            title_match = any(word in title for word in user_lower.split() if len(word) > 2)
            desc_match = any(word in desc for word in user_lower.split() if len(word) > 2)
            
            if title_match or desc_match:
                keyword_results.append({
                    'procedure_index': i,
                    'match_type': 'keyword',
                    'confidence_score': 85 if title_match else 45
                })
        combined = {}
        for result in vector_results:
            idx = result['procedure_index']
            combined[idx] = {
                'procedure_index': idx,
                'vector_score': result['confidence_score'],
                'keyword_score': 0,
                'final_score': result['confidence_score']
            }
        for result in keyword_results:
            idx = result['procedure_index']
            if idx in combined:
                combined[idx]['keyword_score'] = result['confidence_score']
                combined[idx]['final_score'] = (combined[idx]['vector_score'] + result['confidence_score']) / 2
            else:
                combined[idx] = {
                    'procedure_index': idx,
                    'vector_score': 0,
                    'keyword_score': result['confidence_score'],
                    'final_score': result['confidence_score']
                }
        sorted_results = sorted(combined.values(), key=lambda x: x['final_score'], reverse=True)
        
        return sorted_results[:5]  

def gemini_json_analysis(user_message, context_data=None):#######################################################################
    """Sử dụng Gemini để phân tích JSON với context - Enhanced để tìm multiple matches"""
    try:
        API_KEY = "AIzaSyAb-qNix3FNMtLgS9Db1YJwpAEod6B5WrQ"
        url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:generateContent?key={API_KEY}"
        
        prompt = f"""
Phân tích yêu cầu của người dùng và tìm TẤT CẢ thủ tục phù hợp.

YÊU CẦU: "{user_message}"

DỮ LIỆU JSON: {json.dumps(DATA, ensure_ascii=False, indent=2)}

CONTEXT BỔ SUNG: {json.dumps(context_data, ensure_ascii=False) if context_data else "Không có"}

NHIỆM VỤ:
1. So sánh với title, description của từng thủ tục
2. Đánh giá độ tương đồng (0-100)
3. Tìm TẤT CẢ thủ tục có độ tương đồng >= 45%
4. Trả về JSON thuần túy

FORMAT (chỉ JSON):
Nếu tìm thấy NHIỀU thủ tục tương đồng (>=45%):
{{
    "multiple_found": true,
    "matches": [
        {{
            "procedure_index": 0,
            "title": "...",
            "description": "...",
            "confidence": 85,
            "match_reason": "Lý do chọn"
        }},
        {{
            "procedure_index": 1, 
            "title": "...",
            "description": "...",
            "confidence": 75,
            "match_reason": "Lý do chọn"
        }}
    ]
}}

Nếu chỉ có 1 thủ tục phù hợp:
{{
    "found": true,
    "confidence": 85,
    "procedure_index": 0,
    "title": "...",
    "description": "...",
    "steps": [...],
    "note": "...",
    "explanation": "Lý do chọn"
}}

Nếu không tìm thấy:
{{
    "found": false,
    "confidence": 30,
    "reason": "Không match hoặc là câu chào hỏi"
}}

Bỏ qua: chào, hello, hi, cảm ơn đơn thuần
"""
        
        payload = {"contents": [{"parts": [{"text": prompt}]}]}
        headers = {"Content-Type": "application/json"}

        response = requests.post(url, json=payload, headers=headers)
        data = response.json()

        if "candidates" in data and len(data["candidates"]) > 0:
            ai_response = data["candidates"][0]["content"]["parts"][0].get("text", "{}")
            clean_response = ai_response.replace('```json', '').replace('```', '').strip()
            try:
                return json.loads(clean_response)
            except json.JSONDecodeError:
                return {"found": False, "reason": "JSON parsing error"}
        else:
            return {"found": False, "reason": "No AI response"}
    
    except Exception as e:
        logger.error(f"Gemini analysis error: {str(e)}")
        return {"found": False, "reason": f"API error: {str(e)}"}

def gemini_backup_api(user_message, context=None):
    """API backup với data.txt"""
    try:
        API_KEY = "AIzaSyAb-qNix3FNMtLgS9Db1YJwpAEod6B5WrQ"
        url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:generateContent?key={API_KEY}"
        
        prompt = f"""
Trả lời dựa trên dữ liệu backup và context cuộc trò chuyện.

DỮ LIỆU BACKUP: {BACKUP_DATA}

CONTEXT: {json.dumps(context, ensure_ascii=False) if context else "Không có"}

CÂU HỎI: {user_message}

Trả lời một cách hữu ích, tự nhiên và thân thiện.
"""
        
        payload = {"contents": [{"parts": [{"text": prompt}]}]}
        headers = {"Content-Type": "application/json"}

        response = requests.post(url, json=payload, headers=headers)
        data = response.json()

        if "candidates" in data and len(data["candidates"]) > 0:
            return data["candidates"][0]["content"]["parts"][0].get("text", "Xin lỗi, không thể trả lời.")
        else:
            return "Xin lỗi, không thể kết nối AI."
    
    except Exception as e:
        logger.error(f"Backup API error: {str(e)}")
        return f"Lỗi xử lý: {str(e)}"

def gemini_vision_analysis(user_message, image_path):
    """Enhanced Gemini Vision với data.txt integration"""
    try:
        API_KEY = "AIzaSyAb-qNix3FNMtLgS9Db1YJwpAEod6B5WrQ"
        url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:generateContent?key={API_KEY}"
        
        parts = [{"text": f"""
Phân tích ảnh giấy tờ hành chính và trả lời câu hỏi.

DỮ LIỆU THAM KHẢO: {BACKUP_DATA}

CÂU HỎI: {user_message}

NHIỆM VỤ:
1. Nhận diện loại giấy tờ trong ảnh
2. Phân tích nội dung và tình trạng
3. Đưa ra gợi ý thủ tục liên quan
4. Hướng dẫn bước tiếp theo

Format trả về:
- Loại giấy tờ: [nhận diện]
- Tình trạng: [phân tích] 
- Gợi ý thủ tục: [khuyến nghị]
- Bước tiếp theo: [hướng dẫn]
"""}]
        
        if image_path and os.path.exists(image_path):
            with open(image_path, "rb") as image_file:
                image_data = base64.b64encode(image_file.read()).decode()
                ext = image_path.split('.')[-1].lower()
                mime_type = f"image/{ext}" if ext in ['png', 'jpg', 'jpeg', 'webp', 'gif'] else "image/jpeg"
                
                parts.append({
                    "inline_data": {
                        "mime_type": mime_type,
                        "data": image_data
                    }
                })
        
        payload = {"contents": [{"parts": parts}]}
        headers = {"Content-Type": "application/json"}

        response = requests.post(url, json=payload, headers=headers)
        data = response.json()

        if "candidates" in data and len(data["candidates"]) > 0:
            return data["candidates"][0]["content"]["parts"][0].get("text", "Không thể phân tích ảnh.")
        else:
            return "Lỗi phân tích ảnh."
            
    except Exception as e:
        logger.error(f"Vision analysis error: {str(e)}")
        return f"Lỗi xử lý ảnh: {str(e)}"
analyzer = VectorProcedureAnalyzer()

@app.route("/")
def index():
    return render_template("chatbot.html")

@app.route("/chat", methods=["POST"])
def chat():
    try:
        if request.content_type and 'application/json' in request.content_type:
            msg = request.json.get("message", "")
            uploaded_images = []
        else:
            msg = request.form.get("message", "")
            uploaded_images = []
            for key in request.files:
                if key.startswith('image_'):
                    file = request.files[key]
                    if file and file.filename:
                        saved_path = save_uploaded_image(file)
                        if saved_path:
                            uploaded_images.append(saved_path)

        logger.info(f"User message: '{msg}' - Images: {len(uploaded_images)}")
        analyzer.chat_history.append({
            "timestamp": datetime.now().isoformat(),
            "message": msg,
            "images": uploaded_images,
            "type": "user"
        })
        sentiment_analysis = analyzer.sentiment_analyzer.analyze_sentiment(msg)
        adaptive_tone = analyzer.sentiment_analyzer.get_adaptive_response_tone(
            sentiment_analysis['dominant_sentiment']
        )
        
        
        if uploaded_images:
            vision_response = gemini_vision_analysis(msg, uploaded_images[0])
            analyzer.chat_history.append({
                "timestamp": datetime.now().isoformat(),
                "message": vision_response,
                "type": "assistant"
            })
            
            return jsonify({
                "reply": f"{adaptive_tone}\n\n{vision_response}",
                "uploaded_images": uploaded_images,
                "source": "enhanced_gemini_vision",
                "sentiment": sentiment_analysis,
                "features_used": ["sentiment_analysis", "vision_ai", "context_integration"]
            })
        
        hybrid_results = analyzer.hybrid_matching(msg)
        recent_context = list(analyzer.chat_history)[-5:] if analyzer.chat_history else []
        gemini_analysis = gemini_json_analysis(msg, {
            "recent_conversation": recent_context,
            "hybrid_search_results": hybrid_results,
            "sentiment": sentiment_analysis
        })
        
        if gemini_analysis.get("multiple_found"):
            matches = gemini_analysis.get("matches", [])
            procedures = DATA.get('procedures', [])
            suggestions = []
            for match in matches:
                proc_idx = match.get('procedure_index')
                if proc_idx < len(procedures):
                    procedure = procedures[proc_idx]
                    suggestions.append({
                        "procedure_index": proc_idx,
                        "title": procedure.get('title', 'Thủ tục'),
                        "description": procedure.get('description', 'Không có mô tả'),
                        "confidence": match.get('confidence', 0),
                        "match_reason": match.get('match_reason', '')
                    })
            analyzer.chat_history.append({
                "timestamp": datetime.now().isoformat(),
                "message": f"Provided {len(suggestions)} procedure suggestions",
                "type": "assistant"
            })
            
            return jsonify({
                "multiple_procedures": True,
                "suggestions": suggestions,
                "adaptive_tone": adaptive_tone,
                "message": f"{adaptive_tone}\n\nTôi tìm thấy {len(suggestions)} thủ tục có thể phù hợp với yêu cầu của bạn. Vui lòng chọn thủ tục cụ thể:",
                "source": "multiple_gemini_matches",
                "sentiment": sentiment_analysis,
                "features_used": ["multiple_procedure_matching", "sentiment_analysis", "gemini_ai"]
            })
        best_confidence = 0
        if hybrid_results:
            best_confidence = hybrid_results[0]['final_score']
        
        gemini_confidence = gemini_analysis.get('confidence', 0)
        
        final_confidence = max(best_confidence, gemini_confidence)
        procedure_found = False
        procedure_index = 0
        if gemini_analysis.get("found") and gemini_confidence >= 45:
            procedure_found = True
            procedure_index = gemini_analysis.get('procedure_index', 0)
            logger.info(f"GEMINI SINGLE MATCH - Procedure index: {procedure_index}, Confidence: {gemini_confidence}")
        elif hybrid_results and best_confidence >= 70:
            procedure_found = True
            procedure_index = hybrid_results[0]['procedure_index']
            logger.info(f"HYBRID MATCH - Procedure index: {procedure_index}, Confidence: {best_confidence}")
        
        if procedure_found:
            procedures = DATA.get('procedures', [])
            
            if procedure_index < len(procedures):
                procedure = procedures[procedure_index]
                steps = format_procedure_steps(procedure)
                steps[0]["text"] = f"{adaptive_tone}\n\n{steps[0]['text']}"
                analyzer.chat_history.append({
                    "timestamp": datetime.now().isoformat(),
                    "message": f"Provided procedure: {procedure.get('title')}",
                    "type": "assistant"
                })
                
                return jsonify({
                    "steps": steps,
                    "procedure_name": procedure.get('title', 'Thủ tục'),
                    "confidence": "high",
                    "final_confidence_score": final_confidence,
                    "source": "enhanced_matching",
                    "sentiment": sentiment_analysis,
                    "hybrid_results": hybrid_results,
                    "ai_analysis": gemini_analysis,
                    "features_used": [
                        "sentiment_analysis", 
                        "vector_database", 
                        "hybrid_matching", 
                        "conversation_memory",
                        "adaptive_response"
                    ]
                })
        else:
            logger.info(f"FALLBACK MODE - Gemini found: {gemini_analysis.get('found')}, Gemini confidence: {gemini_confidence}, Hybrid confidence: {best_confidence}")
            
            backup_response = gemini_backup_api(msg, {
                "recent_conversation": recent_context,
                "sentiment": sentiment_analysis,
                "search_suggestions": hybrid_results
            })
            if hybrid_results:
                procedures = DATA.get('procedures', [])
                suggestions = []
                for result in hybrid_results[:2]:
                    proc_idx = result['procedure_index']
                    if proc_idx < len(procedures):
                        proc_title = procedures[proc_idx].get('title', f'Thủ tục {proc_idx}')
                        suggestions.append(f"• {proc_title}")
                
                if suggestions:
                    backup_response += f"\n\n Có thể bạn đang tìm:\n" + "\n".join(suggestions)
            analyzer.chat_history.append({
                "timestamp": datetime.now().isoformat(),
                "message": backup_response,
                "type": "assistant"
            })
            
            return jsonify({
                "reply": f"{adaptive_tone}\n\n{backup_response}",
                "confidence": "medium",
                "source": "enhanced_backup_api",
                "sentiment": sentiment_analysis,
                "hybrid_results": hybrid_results,
                "features_used": [
                    "sentiment_analysis",
                    "conversation_memory", 
                    "smart_suggestions",
                    "adaptive_response"
                ]
            })
    
    except Exception as e:
        logger.error(f"Error in chat endpoint: {str(e)}")
        return jsonify({
            "reply": "Xin lỗi, đã có lỗi xảy ra. Vui lòng thử lại!",
            "error": str(e)
        })

@app.route("/select_procedure", methods=["POST"])
def select_procedure():
    """NEW ENDPOINT: Xử lý khi người dùng chọn thủ tục từ danh sách suggestions"""
    try:
        data = request.json
        selected_index = data.get("procedure_index")
        user_message = data.get("original_message", "")
        
        if selected_index is None:
            return jsonify({"error": "No procedure selected"})
        
        procedures = DATA.get('procedures', [])
        
        if selected_index >= len(procedures):
            return jsonify({"error": "Invalid procedure index"})
        procedure = procedures[selected_index]
        steps = format_procedure_steps(procedure)
        
        sentiment_analysis = analyzer.sentiment_analyzer.analyze_sentiment(user_message)
        adaptive_tone = analyzer.sentiment_analyzer.get_adaptive_response_tone(
            sentiment_analysis['dominant_sentiment']
        )
        
        steps[0]["text"] = f"{adaptive_tone}\n\n{steps[0]['text']}"
        
        analyzer.chat_history.append({
            "timestamp": datetime.now().isoformat(),
            "message": f"User selected procedure: {procedure.get('title')}",
            "type": "user_selection"
        })
        
        analyzer.chat_history.append({
            "timestamp": datetime.now().isoformat(),
            "message": f"Provided selected procedure: {procedure.get('title')}",
            "type": "assistant"
        })
        
        return jsonify({
            "steps": steps,
            "procedure_name": procedure.get('title', 'Thủ tục'),
            "confidence": "high",
            "source": "user_selected_procedure",
            "sentiment": sentiment_analysis,
            "features_used": ["user_selection", "sentiment_analysis", "procedure_formatting"]
        })
        
    except Exception as e:
        logger.error(f"Error in select_procedure endpoint: {str(e)}")
        return jsonify({
            "error": f"Lỗi xử lý: {str(e)}"
        })

@app.route("/feedback", methods=["POST"])
def feedback():
    """Enhanced feedback system để cải thiện AI"""
    try:
        feedback_data = request.json
        user_message = feedback_data.get("message", "")
        correct_procedure = feedback_data.get("correct_procedure", "")
        rating = feedback_data.get("rating", 0)
        logger.info(f"Feedback - Message: {user_message}, Correct: {correct_procedure}, Rating: {rating}")
        
        return jsonify({
            "status": "success", 
            "message": "Cảm ơn bạn đã góp ý! Chúng tôi sẽ cải thiện AI dựa trên phản hồi của bạn."
        })
    except Exception as e:
        logger.error(f"Feedback error: {str(e)}")
        return jsonify({"status": "error", "message": "Không thể ghi nhận feedback"})

@app.route("/health")
def health_check():
    """Enhanced health check với tất cả tính năng"""
    procedures_count = len(DATA.get('procedures', []))
    vector_status = analyzer.procedure_vectors is not None
    
    return jsonify({
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "procedures_loaded": procedures_count,
        "backup_data_loaded": len(BACKUP_DATA) > 0,
        "enhanced_features": {
            "sentiment_analysis": True,
            "vector_database": vector_status,
            "semantic_search": vector_status,
            "hybrid_matching": True,
            "conversation_memory": len(analyzer.chat_history),
            "gemini_vision": True,
            "adaptive_responses": True,
            "rag_integration": True,
            "multiple_procedure_suggestions": True
        },
        "logic_flow": {
            "image_handling": "enhanced_gemini_vision + data.txt + context",
            "procedure_matching": "multiple_suggestions -> user_selection -> full_procedure", 
            "fallback": "enhanced_api + data.txt + smart_suggestions"
        }
    })
@app.route("/debug/images")
def debug_images():
    """Debug route to check if images exist"""
    images_dir = os.path.join(app.static_folder, 'images')
    images = []
    
    if os.path.exists(images_dir):
        for filename in os.listdir(images_dir):
            if filename.lower().endswith(('.png', '.jpg', '.jpeg', '.gif', '.webp')):
                images.append({
                    "filename": filename,
                    "path": f"/static/images/{filename}",
                    "exists": True
                })
    
    return jsonify({
        "images_directory": images_dir,
        "images_found": len(images),
        "images": images[:10]  
    })

@app.route("/debug/procedures")
def debug_procedures():
    """Debug route to check loaded procedures"""
    procedures = DATA.get('procedures', [])
    
    procedure_info = []
    for i, proc in enumerate(procedures):
        procedure_info.append({
            "index": i,
            "title": proc.get('title', 'No title'),
            "description": proc.get('description', 'No description')[:100] + "..." if len(proc.get('description', '')) > 100 else proc.get('description', 'No description'),
            "steps_count": len(proc.get('steps', [])),
            "has_images": any(isinstance(step, dict) and step.get('image') for step in proc.get('steps', []))
        })
    
    return jsonify({
        "total_procedures": len(procedures),
        "procedures": procedure_info,
        "vector_database_status": analyzer.procedure_vectors is not None,
        "chat_history_count": len(analyzer.chat_history)
    })

###########
@app.route("/get_procedures", methods=["GET"])
def get_procedures():
    """API để lấy danh sách thủ tục cho menu"""
    try:
        procedures = DATA.get('procedures', [])
        procedure_list = []
        
        for i, procedure in enumerate(procedures):
            procedure_list.append({
                "index": i,
                "title": procedure.get('title', f'Thủ tục {i+1}'),
                "description": procedure.get('description', 'Không có mô tả')[:150] + "..." if len(procedure.get('description', '')) > 150 else procedure.get('description', 'Không có mô tả')
            })
        
        return jsonify({
            "status": "success",
            "procedures": procedure_list,
            "total": len(procedure_list)
        })
        
    except Exception as e:
        logger.error(f"Error in get_procedures: {str(e)}")
        return jsonify({
            "status": "error",
            "message": str(e)
        })
        
if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)