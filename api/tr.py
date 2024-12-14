from flask import Flask, request, jsonify, render_template
import google.generativeai as genai
import os
from dotenv import load_dotenv

# Initialize Flask app
app = Flask(__name__)

# Load environment variables
load_dotenv()

# Set up Gemini API Key from environment variables
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
if GEMINI_API_KEY:
    genai.configure(api_key=GEMINI_API_KEY)

# Initialize the Gemini API model (e.g., gemini-1.5-flash)
model = genai.GenerativeModel("gemini-1.5-flash")

@app.route('/')
def home():
    return render_template('chatbot.html')  # Renders chatbot.html from templates folder

@app.route('/ask-chatbot', methods=['POST'])
def ask_chatbot():
    user_question = request.json.get('question')

    if not user_question:
        return jsonify({"error": "No question provided"}), 400

    try:
        # Use Gemini API to get an answer
        response = model.generate_content(user_question)

        # Get the response text (answer to the user's question)
        answer = response.text

        return jsonify({"answer": answer})

    except Exception as e:
        return jsonify({"error": f"Error from Gemini API: {str(e)}"}), 500

if __name__ == '__main__':
    app.run(debug=True, port=5000)
