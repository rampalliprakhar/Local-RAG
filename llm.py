import os
import psutil
from llama_cpp import Llama

_llm = None
_loaded_model_path = None

def get_system_config():
    """
    Detect the system's CPU and RAM to determine if the model can be loaded.
    More RAM allows for larger models, and more CPU cores can speed up inference.
    """
    # Convert bytes to GB
    available_gb = psutil.virtual_memory().available / (1024 ** 3)  
    cpu_cores = os.cpu_count()

    if available_gb >= 12:
        n_ctx = 8192
    elif available_gb >= 8:
        n_ctx = 4096
    else:
        # Low memory systems may struggle with larger models, so we limit the context window
        n_ctx = 2048

    return {
        "n_ctx": n_ctx,
        "n_threads": cpu_cores,
        "available_ram_gb": round(available_gb, 1),
        "cpu_cores": cpu_cores,
    }

def get_loaded_model_name():
    """
    Return the filename of the currently loaded model, or None if no model is loaded.
    """
    if _loaded_model_path is None:
        return None
    return os.path.basename(_loaded_model_path)

def load_model(model_path):
    """
    Load a GGUF model from the given path.
    If a different model is already loaded, unload it first to free RAM.
    Auto-configures context size and threads based on available system RAM.
    """
    global _llm, _loaded_model_path

    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found: {model_path}")

    # If the same model is already loaded, resuse it
    if _loaded_model_path == model_path and _llm is not None:
        return _llm

    # Unload the previous model to free RAM before loading the new one
    if _llm is not None:
        del _llm
        _llm = None

    cfg = get_system_config()
    print(f"[llm] Available RAM: {cfg['available_ram_gb']}GB - using n_ctx={cfg['n_ctx']} and n_threads={cfg['n_threads']}")

    _llm = Llama(
        model_path=model_path,
        n_ctx=cfg["n_ctx"],
        n_threads=cfg["n_threads"],
        verbose=False
    )
    _loaded_model_path = model_path
    return llm

def get_llm():
    """
    Load the local LLM only once and reuse it.
    This saves memory and speeds up repeated queries.
    """
    if _llm is None:
        # Fallback to a default model if none is loaded, but only if it exists
        default = "models/mistral-7b-instruct-v0.2.Q4_K_M.gguf"
        return load_model(default)
    return _llm

def generate(prompt, max_tokens=300):
    """
    Generate an answer from the LLM, making sure the prompt fits in the model's context window
    """
    llm = get_llm()
    # Truncate prompt if it would exceed the context window
    token_ids = llm.tokenize(prompt.encode())
    # Leave room for the answer
    max_prompt_tokens = llm.n_ctx() - max_tokens - 10
    if len(token_ids) > max_prompt_tokens:
        # If the prompt is too long, truncate it to fit
        token_ids = token_ids[:max_prompt_tokens]
        prompt = llm.detokenize(token_ids).decode("utf-8", errors="ignore")
    output = llm(prompt, max_tokens=max_tokens, temperature=0.7)
    return output["choices"][0]["text"]