import os
from flask import Flask, request, jsonify, render_template
import torch
from transformers import AutoTokenizer
from peft import LoraConfig, get_peft_model, PeftModel

app = Flask(__name__)

# ── lazy-load model on first request to keep startup fast ──
_model = None
_tokenizer = None

def get_model():
    global _model, _tokenizer

    if _model is not None:
        return _model, _tokenizer

    hf_model = os.getenv("HF_MODEL", "EleutherAI/gpt-neox-20b")
    outputs_dir = os.getenv("OUTPUTS_DIR", "outputs")

    print(f"Loading tokenizer from {hf_model}...")
    _tokenizer = AutoTokenizer.from_pretrained(hf_model)
    _tokenizer.pad_token = _tokenizer.eos_token

    # If trained adapters exist, load them; otherwise just load base model
    if os.path.exists(outputs_dir):
        from transformers import AutoModelForCausalLM, BitsAndBytesConfig

        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
        )

        print(f"Loading base model {hf_model}...")
        base_model = AutoModelForCausalLM.from_pretrained(
            hf_model,
            quantization_config=bnb_config,
            device_map={"": 0},
        )

        print(f"Loading LoRA adapters from {outputs_dir}...")
        _model = PeftModel.from_pretrained(base_model, outputs_dir)
    else:
        # Demo/dev mode: lightweight model for testing without GPU
        from transformers import AutoModelForCausalLM
        print("No outputs/ dir found. Loading demo model (gpt2) for dev mode...")
        _tokenizer = AutoTokenizer.from_pretrained("gpt2")
        _tokenizer.pad_token = _tokenizer.eos_token
        _model = AutoModelForCausalLM.from_pretrained("gpt2")

    _model.eval()
    return _model, _tokenizer


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/generate", methods=["POST"])
def generate():
    data = request.get_json()
    prompt = (data.get("prompt") or "").strip()

    if not prompt:
        return jsonify({"error": "Prompt cannot be empty."}), 400

    max_new_tokens = int(data.get("max_tokens", 80))
    max_new_tokens = min(max(max_new_tokens, 10), 200)  # clamp 10–200

    try:
        model, tokenizer = get_model()
        device = next(model.parameters()).device
        inputs = tokenizer(prompt, return_tensors="pt").to(device)

        with torch.no_grad():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=0.7,
                top_p=0.9,
                pad_token_id=tokenizer.eos_token_id,
            )

        full_text = tokenizer.decode(output_ids[0], skip_special_tokens=True)
        # Strip the prompt from the front if echoed
        generated = full_text[len(prompt):].strip() if full_text.startswith(prompt) else full_text

        return jsonify({"response": generated, "prompt": prompt})

    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/health")
def health():
    return jsonify({"status": "ok"})


if __name__ == "__main__":
    port = int(os.getenv("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)