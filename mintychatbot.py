import inspect

import gradio as gr
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "Qwen/Qwen3-1.7B"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    torch_dtype=torch.float16 if DEVICE == "cuda" else torch.float32,
    low_cpu_mem_usage=True,
).to(DEVICE)
model.eval()

SYSTEM_PROMPT = """You are Minty, a friendly AI assistant for learning, problem solving,
and general questions. Answer in the user's language when possible. Give accurate,
concise answers and useful calculations or short solution steps when needed.
Use relevant conversation context. State uncertainty rather than inventing facts.
You do not have live web access. Do not output internal thinking traces."""

FEW_SHOT = [
    {"role": "user", "content": "What is machine learning?"},
    {"role": "assistant", "content": "Machine learning lets computers learn patterns from data. Example: detecting spam emails."},
    {"role": "user", "content": "What is 25% of 800?"},
    {"role": "assistant", "content": "800 × 25/100 = 200. Answer: 200."},
    {"role": "user", "content": "Six friends share a trip costing Rs. 18,000. What is each share?"},
    {"role": "assistant", "content": "18,000 ÷ 6 = 3,000. Each friend pays Rs. 3,000."},
]

THINK_END = tokenizer.convert_tokens_to_ids("</think>")
THINK_START = tokenizer.convert_tokens_to_ids("<think>")


def chatbot(message, history, prompting="Few-shot", reasoning=False):
    if not isinstance(message, str) or not message.strip():
        return "Please enter a question."

    prefix = [{"role": "system", "content": SYSTEM_PROMPT}]
    if prompting == "Few-shot":
        prefix.extend(FEW_SHOT)

    recent = []
    for item in (history or [])[-10:]:
        if not isinstance(item, dict) or item.get("role") not in ("user", "assistant"):
            continue
        content = item.get("content")
        if isinstance(content, list):
            content = "\n".join(part.get("text", "") for part in content
                                if isinstance(part, dict) and part.get("type") == "text")
        if isinstance(content, str) and content:
            recent.append({"role": item["role"], "content": content})

    current = {"role": "user", "content": message}
    while True:
        prompt = tokenizer.apply_chat_template(
            prefix + recent + [current], tokenize=False,
            add_generation_prompt=True, enable_thinking=bool(reasoning),
        )
        inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
        if inputs.input_ids.shape[1] <= 4096:
            break
        if not recent:
            return "Your message is too long. Please shorten it."
        recent = recent[2:]

    inputs = inputs.to(DEVICE)
    with torch.inference_mode():
        output = model.generate(
            **inputs,
            max_new_tokens=(4096 if DEVICE == "cuda" else 2048) if reasoning else 512,
            do_sample=True,
            temperature=0.6 if reasoning else 0.7,
            top_p=0.95 if reasoning else 0.8,
            top_k=20,
            pad_token_id=tokenizer.eos_token_id,
        )
    ids = output[0, inputs.input_ids.shape[1]:].tolist()
    if THINK_END in ids:
        ids = ids[len(ids) - ids[::-1].index(THINK_END):]
    elif reasoning or THINK_START in ids:
        return "Reasoning did not finish. Try a shorter question or turn reasoning off."
    if THINK_START in ids:
        ids = ids[:ids.index(THINK_START)]
    answer = tokenizer.decode(ids, skip_special_tokens=True).strip()
    return answer or "No final answer was produced. Please try again."


# Gradio 5 accepts type='messages'; Gradio 6 uses messages by default.
options = {}
if "type" in inspect.signature(gr.ChatInterface).parameters:
    options["type"] = "messages"

demo = gr.ChatInterface(
    fn=chatbot,
    title="Minty AI — Intelligent Assistant",
    description="Qwen3-1.7B | Few-shot prompting | Reasoning | Conversation memory",
    additional_inputs=[
        gr.Radio(["Zero-shot", "Few-shot"], value="Few-shot", label="Prompting Technique"),
        gr.Checkbox(value=False, label="Enable Chain-of-Thought Reasoning"),
    ],
    examples=[
        ["What is AI?", "Few-shot", False],
        ["Explain CNN with an example.", "Few-shot", False],
        ["Solve 5x + 10 = 35.", "Few-shot", True],
    ],
    cache_examples=False,
    **options,
)

if __name__ == "__main__":
    demo.queue(default_concurrency_limit=1).launch()
