{
 "cells": [
  {
   "cell_type": "markdown",
   "id": "cf6d4229",
   "metadata": {},
   "source": [
    "# Minty AI — Hugging Face Reasoning Chatbot\n",
    "**Model:** Qwen/Qwen3-1.7B | **Interface:** Gradio\n",
    "\n",
    "College demonstration: compare zero-shot and few-shot prompting, enable the model's native thinking mode, and test session memory. The chatbot returns a final answer and useful solution steps, not its raw internal thinking trace.\n",
    "\n",
    "**Run in Google Colab:** Runtime → Change runtime type → T4 GPU → Save. Then Runtime → Run all. The final cell creates a temporary password-protected Gradio link; use the login shown in its output. No Hugging Face token is needed for this public model. Do not put personal information into a shared demo."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "631723aa",
   "metadata": {},
   "outputs": [],
   "source": [
    "%pip install -q \"transformers>=4.52.4,<5\" \"accelerate>=1,<2\" \"gradio>=5.49,<6\""
   ]
  },
  {
   "cell_type": "markdown",
   "id": "94b14cda",
   "metadata": {},
   "source": [
    "## 1. Load the pretrained Hugging Face model\n",
    "The model is downloaded automatically. No model training or paid inference API is required."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "3c9316aa",
   "metadata": {},
   "outputs": [],
   "source": [
    "import torch\n",
    "from transformers import AutoTokenizer, AutoModelForCausalLM\n",
    "\n",
    "if not torch.cuda.is_available():\n",
    "    raise RuntimeError(\"Select a GPU in Runtime → Change runtime type, then Run all again.\")\n",
    "\n",
    "MODEL_ID = \"Qwen/Qwen3-1.7B\"\n",
    "print(\"GPU:\", torch.cuda.get_device_name(0))\n",
    "tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)\n",
    "model = AutoModelForCausalLM.from_pretrained(\n",
    "    MODEL_ID, torch_dtype=torch.float16, device_map=\"auto\"\n",
    ")\n",
    "model.eval()\n",
    "print(\"Minty AI model loaded!\")"
   ]
  },
  {
   "cell_type": "markdown",
   "id": "56ccd15a",
   "metadata": {},
   "source": [
    "## 2. System prompt and few-shot examples\n",
    "Zero-shot uses the system prompt and current conversation. Few-shot additionally includes three sample exchanges to demonstrate the desired answer style."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "559a53ed",
   "metadata": {},
   "outputs": [],
   "source": [
    "SYSTEM_PROMPT = \"\"\"You are Minty, a friendly AI assistant for learning, problem solving,\n",
    "and general questions. Answer in the user's language when possible. Give accurate,\n",
    "concise answers and show useful calculations or short solution steps when needed.\n",
    "Use relevant conversation context. State uncertainty rather than inventing facts.\n",
    "You do not have live web access. Do not output internal thinking traces.\"\"\"\n",
    "\n",
    "FEW_SHOT = [\n",
    "    {\"role\": \"user\", \"content\": \"What is machine learning?\"},\n",
    "    {\"role\": \"assistant\", \"content\": \"Machine learning lets computers learn patterns from data. Example: detecting spam emails.\"},\n",
    "    {\"role\": \"user\", \"content\": \"What is 25% of 800?\"},\n",
    "    {\"role\": \"assistant\", \"content\": \"800 × 25/100 = 200. Answer: 200.\"},\n",
    "    {\"role\": \"user\", \"content\": \"Six friends share a trip costing Rs. 18,000. What is each share?\"},\n",
    "    {\"role\": \"assistant\", \"content\": \"18,000 ÷ 6 = 3,000. Each friend pays Rs. 3,000.\"},\n",
    "]"
   ]
  },
  {
   "cell_type": "markdown",
   "id": "ddb0e3ff",
   "metadata": {},
   "source": [
    "## 3. Chat engine: reasoning and session memory\n",
    "The reasoning toggle is passed into the Qwen3 chat template. Only the final response is decoded after the closing thinking token. Incomplete thinking output is never shown. Recent chat messages are included within a bounded context budget."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "90734feb",
   "metadata": {},
   "outputs": [],
   "source": [
    "import re\n",
    "\n",
    "THINK_END = tokenizer.convert_tokens_to_ids(\"</think>\")\n",
    "THINK_START = tokenizer.convert_tokens_to_ids(\"<think>\")\n",
    "\n",
    "\n",
    "def build_messages(message, history, prompting):\n",
    "    prefix = [{\"role\": \"system\", \"content\": SYSTEM_PROMPT}]\n",
    "    if prompting == \"Few-shot\":\n",
    "        prefix += FEW_SHOT\n",
    "    recent = []\n",
    "    for item in (history or [])[-10:]:\n",
    "        if isinstance(item, dict) and item.get(\"role\") in (\"user\", \"assistant\"):\n",
    "            if isinstance(item.get(\"content\"), str):\n",
    "                recent.append({\"role\": item[\"role\"], \"content\": item[\"content\"]})\n",
    "    return prefix, recent, {\"role\": \"user\", \"content\": message}\n",
    "\n",
    "\n",
    "def chatbot(message, history, prompting=\"Few-shot\", reasoning=True):\n",
    "    if not isinstance(message, str) or not message.strip():\n",
    "        return \"Please enter a question.\"\n",
    "    prefix, recent, current = build_messages(message, history, prompting)\n",
    "    while True:\n",
    "        prompt = tokenizer.apply_chat_template(\n",
    "            prefix + recent + [current], tokenize=False,\n",
    "            add_generation_prompt=True, enable_thinking=bool(reasoning)\n",
    "        )\n",
    "        inputs = tokenizer(prompt, return_tensors=\"pt\", add_special_tokens=False)\n",
    "        if inputs.input_ids.shape[1] <= 4096:\n",
    "            break\n",
    "        if recent:\n",
    "            recent = recent[2:]\n",
    "        else:\n",
    "            return \"Your message is too long for this demo. Please shorten it.\"\n",
    "    inputs = inputs.to(model.device)\n",
    "    with torch.inference_mode():\n",
    "        output = model.generate(\n",
    "            **inputs, max_new_tokens=4096 if reasoning else 768,\n",
    "            do_sample=True, temperature=0.6 if reasoning else 0.7,\n",
    "            top_p=0.95 if reasoning else 0.8, top_k=20,\n",
    "            pad_token_id=tokenizer.eos_token_id\n",
    "        )\n",
    "    ids = output[0, inputs.input_ids.shape[1]:].tolist()\n",
    "    if THINK_END in ids:\n",
    "        last_end = len(ids) - 1 - ids[::-1].index(THINK_END)\n",
    "        ids = ids[last_end + 1:]\n",
    "    elif reasoning or THINK_START in ids:\n",
    "        return \"Reasoning did not finish. Try a shorter question or switch reasoning off.\"\n",
    "    if THINK_START in ids:\n",
    "        ids = ids[:ids.index(THINK_START)]\n",
    "    answer = tokenizer.decode(ids, skip_special_tokens=True).strip()\n",
    "    return answer or \"No final answer was produced. Please try again.\""
   ]
  },
  {
   "cell_type": "markdown",
   "id": "0ca152c7",
   "metadata": {},
   "source": [
    "## 4. Test plan\n",
    "Use these questions in the interface. Compare zero-shot versus few-shot with reasoning off, then switch reasoning on. Model outputs can vary; these are expected results, not measured scores.\n",
    "\n",
    "| Test | Expected result |\n",
    "|---|---|\n",
    "| What is AI? | Short definition |\n",
    "| What is 18% of 2500? | 450 |\n",
    "| Solve 5x + 10 = 35. | x = 5 |\n",
    "| Six people split Rs. 18,000. | Rs. 3,000 each |\n",
    "| My name is Alex. → What is my name? | Alex (in the same chat) |\n",
    "\n",
    "For a simple demonstration, ask the same calculation with both reasoning settings. This shows the toggle but does not prove one mode is always better."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "5d3a78dd",
   "metadata": {},
   "outputs": [],
   "source": [
    "# Quick integration check before opening the UI.\n",
    "print(\"Smoke test (expected: 200):\")\n",
    "print(chatbot(\"Calculate 25% of 800.\", [], \"Few-shot\", False))"
   ]
  },
  {
   "cell_type": "markdown",
   "id": "0b345f76",
   "metadata": {},
   "source": [
    "## 5. Launch Minty AI\n",
    "Open the generated share URL and sign in using the randomly generated credentials printed below. The server runs only while the Colab runtime stays active; the temporary URL is not a permanent deployment."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "f8d4983b",
   "metadata": {},
   "outputs": [],
   "source": [
    "import gradio as gr\n",
    "import secrets\n",
    "\n",
    "password = secrets.token_urlsafe(12)\n",
    "print(\"Demo username: minty\")\n",
    "print(\"Demo password:\", password)\n",
    "\n",
    "with gr.Blocks(theme=gr.themes.Soft()) as demo:\n",
    "    gr.Markdown(\"# Minty AI\\nIntelligent Reasoning Chatbot · Powered by Qwen3\")\n",
    "    with gr.Row():\n",
    "        prompting = gr.Radio([\"Zero-shot\", \"Few-shot\"], value=\"Few-shot\", label=\"Prompting technique\")\n",
    "        reasoning = gr.Checkbox(value=True, label=\"Enable reasoning mode\")\n",
    "    gr.ChatInterface(\n",
    "        fn=chatbot, type=\"messages\",\n",
    "        chatbot=gr.Chatbot(type=\"messages\", height=460),\n",
    "        textbox=gr.Textbox(placeholder=\"Ask Minty anything...\", container=False),\n",
    "        additional_inputs=[prompting, reasoning],\n",
    "        examples=[\n",
    "            [\"What is AI?\", \"Zero-shot\", False],\n",
    "            [\"Calculate 18% of 2500.\", \"Few-shot\", True],\n",
    "            [\"Solve 5x + 10 = 35.\", \"Few-shot\", True],\n",
    "        ],\n",
    "        cache_examples=False\n",
    "    )\n",
    "\n",
    "demo.queue(default_concurrency_limit=1).launch(share=True, auth=(\"minty\", password))"
   ]
  }
 ],
 "metadata": {
  "accelerator": "GPU",
  "colab": {
   "provenance": []
  },
  "kernelspec": {
   "display_name": "Python 3",
   "language": "python",
   "name": "python3"
  },
  "language_info": {
   "name": "python"
  }
 },
 "nbformat": 4,
 "nbformat_minor": 5
}
