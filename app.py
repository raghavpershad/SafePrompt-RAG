from flask import Flask, render_template, request, jsonify
from detector import PromptInjectionDetector
from rag import RAGPipeline
import os

app = Flask(__name__)

# Note: Ensure ollama is running locally and has the specific model downloaded (e.g. `ollama run llama3`)
try:
    print("Initializing Prompt Detector...")
    detector = PromptInjectionDetector(dataset_path="attack_dataset.txt")
    print("Initializing RAG Pipeline...")
    rag_chain = RAGPipeline(knowledge_path="knowledge.txt", model_name="llama3")
    print("Initialization Complete.")
except Exception as e:
    print(f"Error during initialization: {e}")
    detector = None
    rag_chain = None

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/chat", methods=["POST"])
def chat():
    data = request.json
    user_message = data.get("message", "")
    
    if not user_message:
        return jsonify({"response": "Please provide a message.", "status": "error"})
        
    if detector is None or rag_chain is None:
        return jsonify({"response": "System is currently unavailable.", "status": "error"})

    safety_result = detector.detect(user_message)
    
    if not safety_result["is_safe"]:
        # Block malicious prompt
        return jsonify({
            "response": "⚠️ Safety Violation Detected: I cannot process this request.",
            "status": "blocked",
            "metadata": safety_result
        })
        
    answer = rag_chain.query(user_message)
    
    return jsonify({
        "response": answer,
        "status": "success",
        "metadata": safety_result
    })

if __name__ == "__main__":
    app.run(debug=True, use_reloader=False, port=5000)
