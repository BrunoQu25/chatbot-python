from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import torch

model_name = "facebook/blenderbot-400M-distill"

# device handling
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# modern tokenizer/model load: prefer fast tokenizer when available
tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
model.to(device)

conversation_history = []


def make_prompt(history, user_input, max_utterances=3):
    """Build a simple prompt from the last few turns. Keeps it short so the tokenizer can truncate."""
    if history:
        trimmed = history[-(max_utterances * 2):]
        history_string = "\n".join(trimmed)
        return history_string + "\n" + user_input
    return user_input


def chat(input_text):
    
    try:
        prompt = make_prompt(conversation_history, input_text)

        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)
        inputs = {k: v.to(device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=60,
                do_sample=True,
                top_p=0.9,
                temperature=0.7,
                pad_token_id=tokenizer.eos_token_id,
            )

        response = tokenizer.batch_decode(outputs, skip_special_tokens=True)[0].strip()

        conversation_history.append(input_text)
        conversation_history.append(response)

        return response
    except KeyboardInterrupt:
        print("\nExiting...")