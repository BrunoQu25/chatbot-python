from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
from chatbot import chat

app = Flask(__name__)
CORS(app)

@app.route('/', methods=['GET'])
def home():
    return render_template('index.html')


@app.route("/chat", methods=["POST"])
def chat_route():
    data = request.get_json(silent=True)
    if not data or 'prompt' not in data:
        return jsonify({"error": "JSON body with 'prompt' field required"}), 400

    input_text = data['prompt']
    bot_response = chat(input_text)
    return jsonify({"response": bot_response})


if __name__ == "__main__":
    app.run(debug=True)
