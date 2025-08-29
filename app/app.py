import gradio as gr
from utils import classify_image, ask_deepseek

def start_chat(image):
    print(f"Image received: {image}") 
    short, full, confidence = classify_image(image)
    diagnosis_text = f"🧪 Detected: **{full} ({short})** with confidence {confidence:.2f}\n\n💬 Ask me anything about this condition below!"
    # Reset chat history and diagnosis introduction flag
    return diagnosis_text, short, full, [], full, False  # diagnosis_introduced = False

def is_greeting(message: str) -> bool:
    greetings = ["hello", "hi", "hey", "good morning", "good afternoon", "good evening"]
    return message.strip().lower() in greetings

def is_relevant_to_disease(message: str, disease_name: str) -> bool:
    message = message.lower()
    keywords = disease_name.lower().split()
    # Disease name mentioned explicitly
    disease_mentioned = any(k in message for k in keywords)

    # Common phrases indicating disease-related questions
    indirect_phrases = [
        "this disease",
        "this condition",
        "more about",
        "tell me more",
        "explain",
        "treatment",
        "symptoms",
        "what is",
        "how to treat",
    ]
    indirect_mentioned = any(phrase in message for phrase in indirect_phrases)

    return disease_mentioned or indirect_mentioned

def chat(message, chat_history, disease_full, diagnosis_introduced):
    if chat_history is None:
        chat_history = []

    chat_history.append({"role": "user", "content": message})
    new_diagnosis_introduced = diagnosis_introduced
    response = None

    # If diagnosis not yet introduced, greet + mention diagnosis on first relevant message
    if not diagnosis_introduced and disease_full:
        if is_greeting(message):
            response = (
                f"Hello! The image you uploaded above was classified as **{disease_full}**. "
                "If you have any questions about this condition, feel free to ask!"
            )
            new_diagnosis_introduced = True
        else:
            response = (
                f"The image you uploaded was classified as **{disease_full}**. "
                "Feel free to ask me anything about this condition!"
            )
            new_diagnosis_introduced = True

        chat_history.append({"role": "assistant", "content": response})
        return "", chat_history, new_diagnosis_introduced

    # After diagnosis introduction, handle user queries normally
    system_prompt = (
        "You are a helpful medical assistant. "
        f"The user has a diagnosis: {disease_full}. "
        "Provide detailed info when the user asks about symptoms, treatments, or the disease. "
        "If the question is unrelated or generic, respond accordingly without repeating the diagnosis."
    )
    messages_for_api = [{"role": "system", "content": system_prompt}]
    messages_for_api += chat_history

    bot_reply = ask_deepseek(messages_for_api)
    chat_history.append({"role": "assistant", "content": bot_reply})

    return "", chat_history, new_diagnosis_introduced


with gr.Blocks() as demo:
    gr.Markdown("# Skin Disease Classifier + Free Medical Chatbot")

    with gr.Row():
        image_input = gr.Image(type="pil", label="Upload Skin Image")
        diagnosis_output = gr.Textbox(label="Diagnosis", interactive=False)

    chatbot = gr.Chatbot(type="messages")  # Use "messages" for role/content format
    msg_input = gr.Textbox(show_label=False, placeholder="Ask about your diagnosis here...")
    send_btn = gr.Button("Send")
    clear_btn = gr.ClearButton([image_input, diagnosis_output, chatbot, msg_input])

    # Hidden states for labels, chat history, and diagnosis introduction flag
    short_label = gr.State()
    full_label = gr.State()
    chat_history = gr.State([])
    diagnosis_introduced = gr.State(False)

    # When image uploaded, classify and reset chat & diagnosis introduction flag
    image_input.change(
        fn=start_chat,
        inputs=[image_input],
        outputs=[diagnosis_output, short_label, full_label, chat_history, full_label, diagnosis_introduced],
    )

    # When user sends message, chat using DeepSeek API with diagnosis context and flag
    send_btn.click(
        fn=chat,
        inputs=[msg_input, chat_history, full_label, diagnosis_introduced],
        outputs=[msg_input, chatbot, diagnosis_introduced]
    )

demo.queue()
demo.launch()
