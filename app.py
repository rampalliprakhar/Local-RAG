import os
import gradio as gr
from search import search
from rerank import rerank
from llm import get_llm, load_model, get_system_config, get_loaded_model_name
from ingest import ingest
from config import TOP_K_FINAL

# Build the prompt for the language model, including the context and the user's question
def _build_prompt(context, query):
    return (
        f"[INST] You are a helpful assistant. Answer ONLY using the context below. "
        f"If the answer is not in the context, say 'I don't have information on that in my notes.'\n\n"
        f"Context:\n{context}\n\nQuestion: {query} [/INST]"
    )

# Format the sources (chunks of documents) used to answer the question, for display in the UI
def _format_sources(docs):
    if not docs:
        return "*No sources.*"
    parts = []
    for i, doc in enumerate(docs, 1):
        fname = os.path.basename(doc["path"])
        snippet = doc["content"][:250].replace("\n", " ")
        parts.append(f"**{i}. {fname}**: chunk {doc['chunk_id']}\n> {snippet}…")
    return "\n\n---\n\n".join(parts)

# Scan the models/ folder and return a list of .gguf filenames found
def _scan_models():
    folder = "models"
    if not os.path.isdir(folder):
        return []
    return [f for f in os.listdir(folder) if f.endswith(".gguf")]

# Return a markdown string showing detected RAM, CPU, and loaded model.
def _system_info_md():
    cfg = get_system_config()
    model = get_loaded_model_name() or "None loaded"
    return (
        f"**RAM available:** {cfg['available_ram_gb']} GB  \n"
        f"**CPU cores:** {cfg['cpu_cores']}  \n"
        f"**Auto n_ctx:** {cfg['n_ctx']}  \n"
        f"**Loaded model:** {model}"
    )

# Load the model chosen from the dropdown. Shows status in the UI
def load_selected_model(model_filename):
    if not model_filename:
        return "Please select a model.", _system_info_md()
    model_path = os.path.join("models", model_filename)
    try:
        load_model(model_path)
        return f"Loaded model: {model_filename}", _system_info_md()
    except FileNotFoundError as e:
        return f"{e}", _system_info_md()
    except Exception as e:
        return f"Error loading model: {e}", _system_info_md()

# This function handles the main Q&A logic and streams the answer as it is generated
def stream_answer(query, history, top_k):
    # If the user did not type any question, prompt them to do so
    if not query.strip():
        yield history, "*Ask a question to see sources.*"
        return

    try:
        # Step 1: Find relevant document chunks using semantic search
        candidates = search(query)
        if not candidates:
            msg = "No relevant documents found. Run ingestion first."
            # Add the user's question and a message from the assistant to the chat history
            yield history + [{"role": "user", "content": query},
                             {"role": "assistant", "content": msg}], "*No sources.*"
            return
        
        # Step 2: Rerank the candidate chunks to find the most relevant ones
        top_docs = rerank(query, candidates, int(top_k))
        # Combine the top chunks into a single context string
        context = "\n\n".join([d["content"] for d in top_docs])
        # Build the prompt for the language model
        prompt = _build_prompt(context, query)

        # Step 3: Generate the answer using the local language model
        llm = get_llm()
        token_ids = llm.tokenize(prompt.encode())
        max_tokens = 300
        max_prompt_tokens = llm.n_ctx() - max_tokens - 10
        # If the prompt is too long, truncate it to fit the model's context window
        if len(token_ids) > max_prompt_tokens:
            token_ids = token_ids[:max_prompt_tokens]
            prompt = llm.detokenize(token_ids).decode("utf-8", errors="ignore")

        # Prepare the sources markdown for display
        sources_md = _format_sources(top_docs)
        # Add the user's question and an empty assistant message to the chat history
        history = history + [{"role": "user", "content": query},
                              {"role": "assistant", "content": ""}]
        partial = ""
        # Stream the answer token by token as it is generated
        for chunk in llm(prompt, max_tokens=max_tokens, temperature=0.7, stream=True):
            partial += chunk["choices"][0]["text"]
            history[-1] = {"role": "assistant", "content": partial}
            yield history, sources_md

    # Handle the case where the model file is missing
    except FileNotFoundError as e:
        yield history + [{"role": "user", "content": query},
                         {"role": "assistant", "content": f"{e}"}], ""
    # Handle any other errors gracefully
    except Exception as e:
        yield history + [{"role": "user", "content": query},
                         {"role": "assistant", "content": f"Error: {e}"}], ""

# This function runs the ingestion process to index new documents
def run_ingest(folder):
    if not folder.strip():
        return "Please enter a folder path."
    if not os.path.isdir(folder):
        return f"Folder not found: {folder}"
    try:
        ingest(folder)
        return "Ingestion complete."
    except Exception as e:
        return f"{e}"

# Custom CSS
CSS = """
footer { display: none !important; }
.source-panel { background: #f4f6f9; border-radius: 10px; padding: 14px; }
"""
# Build the Gradio UI
with gr.Blocks(title="Local RAG") as demo:

    # Title and description
    gr.Markdown("# Local RAG\n*Semantic Q&A over your local notes: fully offline.*")

    with gr.Row():

        # Left sidebar: settings and ingestion controls
        with gr.Column(scale=1, min_width=250):
            gr.Markdown("### System")
            system_info = gr.Markdown(value=_system_info_md())

            gr.Markdown("---")

            gr.Markdown("### Model")
            detected_models = _scan_models()
            model_dropdown = gr.Dropdown(
                choices=detected_models,
                value=detected_models[0] if detected_models else None,
                label="Select model (.gguf)",
                allow_custom_value=False
            )
            load_model_btn = gr.Button("Load Model", variant="primary", size="sm")
            model_status = gr.Textbox(label="Status", interactive=False, lines=1)
            load_model_btn.click(
                fn=load_selected_model,
                inputs=model_dropdown,
                outputs=[model_status, system_info]
            )

            gr.Markdown("---")
            
            gr.Markdown("### Settings")
            top_k_slider = gr.Slider(
                minimum=1, maximum=10, value=TOP_K_FINAL, step=1,
                label="Sources to use (Top K)"
            )
            gr.Markdown("---")
            gr.Markdown("### Ingest Documents")
            folder_input = gr.Textbox(
                label="Folder path", value="data/notes", placeholder="data/notes"
            )
            ingest_btn = gr.Button("Ingest", variant="secondary", size="sm")
            ingest_status = gr.Textbox(label="Status", interactive=False, lines=2)
            # When the ingest button is clicked, run the ingestion process
            ingest_btn.click(fn=run_ingest, inputs=folder_input, outputs=ingest_status)

        # Main area: chat interface and sources display
        with gr.Column(scale=3):
            # Chatbot displays the conversation history
            chatbot = gr.Chatbot(
                height=440,
                show_label=False,
                placeholder="*Ask something about your notes to get started.*"
            )
            with gr.Row():
                # Textbox for user to enter their question
                query_input = gr.Textbox(
                    placeholder="Ask something about your notes…",
                    show_label=False, scale=5, container=False
                )
                # Button to submit the question
                ask_btn = gr.Button("Ask ➤", variant="primary", scale=1)
                # Button to clear the chat
                clear_btn = gr.Button("Clear", variant="secondary", scale=1)

            # Section to display the sources used for the answer
            gr.Markdown("### Sources Used")
            sources_output = gr.Markdown(
                value="*Sources will appear here after asking a question.*",
                elem_classes=["source-panel"]
            )
    
    # Event handlers for the UI
    ask_btn.click(
        fn=stream_answer,
        inputs=[query_input, chatbot, top_k_slider],
        outputs=[chatbot, sources_output]
    )
    query_input.submit(
        fn=stream_answer,
        inputs=[query_input, chatbot, top_k_slider],
        outputs=[chatbot, sources_output]
    )
    clear_btn.click(
        fn=lambda: ([], "*Sources will appear here after asking a question.*"),
        outputs=[chatbot, sources_output]
    )

# Launch the Gradio app
if __name__ == "__main__":
    demo.launch(
        inbrowser=True,
        theme=gr.themes.Soft(primary_hue="blue", neutral_hue="slate"),
        css=CSS
    )