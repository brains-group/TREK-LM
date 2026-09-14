"""
Interactive Gradio demo for FedTREK-LM.

The user picks one of several Personal Knowledge Graphs (PKGs), each capturing a
distinct movie taste profile, optionally *evolves* the PKG by adding new liked or
disliked movies, and asks the federated, KTO-fine-tuned lightweight LLM for a
movie recommendation. The demo shows both the PKG that conditions the model and
the recommendation it produces, and lets the user watch the recommendation change
as the PKG grows.

Usage:
    python demo/app.py --lora_path /path/to/federated/adapter \
                       --base_model_path Qwen/Qwen3-0.6B

The base model is pulled from the Hugging Face Hub; the LoRA adapter path points
to the released federated checkpoint (see demo/README.md). If no adapter is
given, the untuned base model is used, which is useful only for smoke-testing
the interface.
"""

import argparse
import json
import os
import sys

# Allow running as `python demo/app.py` from the repository root.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import gradio as gr

from demo.pkg_library import (
    PKG_LIBRARY,
    build_system_prompt,
    list_profiles,
    clone_profile,
    add_preference,
)
from demo.recommender import Recommender
from utils import constants as C
from utils.uri_helpers import get_movie_uri


AUTOCOMPLETE_MOVIES = [
    "Dune (2021)",
    "Shrek (2001)",
    "Shrek 2 (2004)",
    "The Lord of the Rings: The Fellowship of the Ring (2001)",
    "The Lord of the Rings: The Two Towers (2002)",
    "The Lord of the Rings: The Return of the King (2003)",
    "Star Wars (1977)",
    "The Empire Strikes Back (1980)",
    "The Silence of the Lambs (1991)",
    "Pulp Fiction (1994)",
    "The Lion King (1994)",
    "Goodfellas (1990)",
    "Jurassic Park (1993)",
    "Titanic (1997)",
    "The Truman Show (1998)",
    "Gladiator (2000)",
    "Amelie (2001)",
    "Eternal Sunshine of the Spotless Mind (2004)",
    "Pan's Labyrinth (2006)",
    "Ratatouille (2007)",
    "WALL-E (2008)",
    "Avatar (2009)",
    "The Social Network (2010)",
    "The Grand Budapest Hotel (2014)",
    "Whiplash (2014)",
    "Inside Out (2015)",
    "Moonlight (2016)",
    "Parasite (2019)",
    "Everything Everywhere All at Once (2022)",
]


def movie_autocomplete_options():
    """Return unique title/URI pairs used by the movie-title autocomplete."""
    titles = set(AUTOCOMPLETE_MOVIES)
    for profile in PKG_LIBRARY.values():
        titles.update(profile.get("liked", []))
        titles.update(profile.get("disliked", []))
    return [
        {"title": title, "uri": str(get_movie_uri(title))}
        for title in sorted(titles, key=str.casefold)
    ]


def movie_autocomplete_javascript():
    """Build the client-side controller for the autocomplete menu."""
    options = json.dumps(movie_autocomplete_options()).replace("</", "<\\/")
    return f"""
() => {{
  const movies = {options};
  const inputRoot = document.getElementById("movie-title-input");
  const menu = document.getElementById("movie-autocomplete");
  if (!inputRoot || !menu) return;

  const input = inputRoot.querySelector("textarea, input");
  if (!input) return;
  let activeIndex = -1;
  let matches = [];

  const positionMenu = () => {{
    if (menu.hidden) return;
    // Measure the input itself, not the Column or HTML component wrappers.
    const anchor = input.getBoundingClientRect();
    const parent = menu.offsetParent;
    if (!parent) return;
    const origin = parent.getBoundingClientRect();
    menu.style.top = `${{anchor.bottom - origin.top - parent.clientTop + parent.scrollTop}}px`;
    menu.style.left = `${{anchor.left - origin.left - parent.clientLeft + parent.scrollLeft}}px`;
    menu.style.width = `${{anchor.width}}px`;
  }};

  const closeMenu = () => {{
    menu.hidden = true;
    menu.replaceChildren();
    activeIndex = -1;
  }};

  const choose = (movie) => {{
    input.value = movie.title;
    input.dispatchEvent(new Event("input", {{ bubbles: true }}));
    input.dispatchEvent(new Event("change", {{ bubbles: true }}));
    closeMenu();
    input.focus();
  }};

  const setActive = (index) => {{
    const items = menu.querySelectorAll(".movie-autocomplete-option");
    items.forEach((item, itemIndex) =>
      item.classList.toggle("active", itemIndex === index)
    );
    activeIndex = index;
    if (items[index]) items[index].scrollIntoView({{ block: "nearest" }});
  }};

  const render = () => {{
    const query = input.value.trim().toLocaleLowerCase();
    if (!query) {{ closeMenu(); return; }}

    matches = movies
      .filter((movie) => movie.title.toLocaleLowerCase().includes(query))
      .sort((a, b) => {{
        const aStarts = a.title.toLocaleLowerCase().startsWith(query);
        const bStarts = b.title.toLocaleLowerCase().startsWith(query);
        return Number(bStarts) - Number(aStarts) || a.title.localeCompare(b.title);
      }})
      .slice(0, 8);
    menu.replaceChildren();
    activeIndex = -1;

    for (const [index, movie] of matches.entries()) {{
      const option = document.createElement("button");
      option.type = "button";
      option.className = "movie-autocomplete-option";
      option.setAttribute("role", "option");
      const title = document.createElement("span");
      title.className = "movie-autocomplete-title";
      title.textContent = movie.title;
      const uri = document.createElement("span");
      uri.className = "movie-autocomplete-uri";
      uri.textContent = movie.uri;
      option.append(title, uri);
      option.addEventListener("mousedown", (event) => event.preventDefault());
      option.addEventListener("click", () => choose(movie));
      option.addEventListener("mousemove", () => setActive(index));
      menu.append(option);
    }}
    menu.hidden = matches.length === 0;
    positionMenu();
  }};

  const resizeObserver = new ResizeObserver(positionMenu);
  resizeObserver.observe(inputRoot);
  resizeObserver.observe(input);
  window.addEventListener("resize", positionMenu);
  input.setAttribute("autocomplete", "off");
  input.setAttribute("aria-autocomplete", "list");
  input.setAttribute("aria-controls", "movie-autocomplete");
  input.addEventListener("input", render);
  input.addEventListener("focus", render);
  input.addEventListener("keydown", (event) => {{
    if (menu.hidden || !matches.length) return;
    if (event.key === "ArrowDown") {{
      event.preventDefault();
      setActive((activeIndex + 1) % matches.length);
    }} else if (event.key === "ArrowUp") {{
      event.preventDefault();
      setActive((activeIndex - 1 + matches.length) % matches.length);
    }} else if (event.key === "Enter" && activeIndex >= 0) {{
      event.preventDefault();
      choose(matches[activeIndex]);
    }} else if (event.key === "Escape") {{
      closeMenu();
    }}
  }});
  input.addEventListener("blur", () => window.setTimeout(closeMenu, 100));
}}
"""


AUTOCOMPLETE_CSS = """
#movie-autocomplete-field {
  position: relative;
  z-index: 100;
  overflow: visible !important;
}
#movie-autocomplete-host {
  position: absolute;
  top: 0;
  left: 0;
  right: 0;
  z-index: 1000;
  min-height: 0;
  margin: 0 !important;
  padding: 0 !important;
  overflow: visible !important;
}
#movie-autocomplete {
  position: absolute;
  box-sizing: border-box;
  margin: 0 !important;
  max-height: 320px;
  overflow-y: auto;
  border: 1px solid var(--border-color-primary);
  border-radius: 0 0 8px 8px;
  background: var(--background-fill-primary);
  box-shadow: 0 8px 18px rgba(0, 0, 0, .14);
}
#movie-autocomplete[hidden] { display: none; }
.movie-autocomplete-option {
  display: flex;
  width: 100%;
  flex-direction: column;
  align-items: flex-start;
  gap: 2px;
  padding: 9px 12px;
  border: 0;
  border-bottom: 1px solid var(--border-color-primary);
  border-radius: 0;
  background: transparent;
  color: var(--body-text-color);
  text-align: left;
  cursor: pointer;
}
.movie-autocomplete-option:last-child { border-bottom: 0; }
.movie-autocomplete-option:hover,
.movie-autocomplete-option.active { background: var(--background-fill-secondary); }
.movie-autocomplete-title { font-weight: 600; }
.movie-autocomplete-uri {
  max-width: 100%;
  overflow: hidden;
  color: var(--body-text-color-subdued);
  font-family: var(--font-mono);
  font-size: .78rem;
  text-overflow: ellipsis;
  white-space: nowrap;
}
"""


def format_pkg_markdown(profile):
    """Renders a profile's liked/disliked movies as Markdown for display."""
    liked = "\n".join(f"- 👍 {m}" for m in profile.get("liked", [])) or "- _(none)_"
    disliked = (
        "\n".join(f"- 👎 {m}" for m in profile.get("disliked", [])) or "- _(none)_"
    )
    return (
        f"**{profile['name']}** &mdash; {profile['description']}\n\n"
        f"**Liked movies**\n{liked}\n\n"
        f"**Disliked movies**\n{disliked}"
    )


def pretty_jsonld(profile):
    """Returns the PKG's JSON-LD block (extracted from the system prompt) for display."""
    prompt = build_system_prompt(profile)
    start = prompt.find("{")
    end = prompt.rfind("}")
    if start != -1 and end != -1:
        try:
            return json.dumps(json.loads(prompt[start : end + 1]), indent=2)
        except json.JSONDecodeError:
            pass
    return prompt


def build_ui(recommender):
    """Constructs the Gradio Blocks interface bound to a loaded recommender."""
    default_key = list_profiles()[0][0]
    choices = [(name, key) for key, name in list_profiles()]

    def on_select(profile_key):
        """Load (reset to) the chosen library PKG."""
        profile = clone_profile(profile_key)
        return (
            profile,
            format_pkg_markdown(profile),
            pretty_jsonld(profile),
            f"Loaded the '{profile['name']}' PKG.",
        )

    def on_add(profile, movie, relation):
        """Evolve the current PKG by adding a liked/disliked movie."""
        profile, message = add_preference(profile, movie, relation)
        return (
            profile,
            format_pkg_markdown(profile),
            pretty_jsonld(profile),
            message,
            "",  # clear the movie textbox
        )

    def on_reset(profile):
        """Restore the current PKG to its original library state."""
        key = profile.get("_key", default_key)
        profile = clone_profile(key)
        return (
            profile,
            format_pkg_markdown(profile),
            pretty_jsonld(profile),
            "Reverted the PKG to its original state.",
        )

    def on_recommend(profile, user_request):
        """Generate a recommendation for the current (possibly evolved) PKG."""
        system_prompt = build_system_prompt(profile)
        result = recommender.recommend(system_prompt, user_request)
        if result["recommendations"]:
            recs_md = "\n".join(f"- 🎬 {r}" for r in result["recommendations"])
        else:
            recs_md = "_The model did not return a parseable recommendation list._"
        return recs_md, result["raw"]

    with gr.Blocks(
        title="FedTREK-LM Demo",
        css=AUTOCOMPLETE_CSS,
        js=movie_autocomplete_javascript(),
    ) as demo:
        gr.Markdown(
            "# FedTREK-LM: Personalized Movie Recommendations over Personal "
            "Knowledge Graphs\n"
            "Pick a Personal Knowledge Graph (PKG), optionally **evolve** it by "
            "adding new preferences, then ask the federated, KTO-fine-tuned "
            "lightweight LLM for a movie recommendation. The model reasons over "
            "the structured PKG to suggest movies the user has not already seen."
        )

        # Holds the current, possibly-evolved PKG for the session.
        profile_state = gr.State(clone_profile(default_key))

        with gr.Row():
            with gr.Column(scale=1):
                selector = gr.Dropdown(
                    choices=choices,
                    value=default_key,
                    label="Choose a Personal Knowledge Graph",
                )
                pkg_view = gr.Markdown(
                    format_pkg_markdown(PKG_LIBRARY[default_key])
                )
                with gr.Accordion("View PKG as JSON-LD", open=False):
                    jsonld_view = gr.Code(
                        value=pretty_jsonld(PKG_LIBRARY[default_key]),
                        language="json",
                        label="PKG (JSON-LD)",
                    )
                with gr.Accordion("Evolve this PKG", open=True):
                    gr.Markdown(
                        "Add a new preference to simulate the PKG evolving as the "
                        "user interacts, then re-run to see how the recommendation "
                        "changes."
                    )
                    with gr.Column(elem_id="movie-autocomplete-field"):
                        movie_box = gr.Textbox(
                            label="Movie title (e.g., Dune (2021))",
                            lines=1,
                            elem_id="movie-title-input",
                        )
                        gr.HTML(
                            '<div id="movie-autocomplete" role="listbox" hidden>'
                            "</div>",
                            elem_id="movie-autocomplete-host",
                        )
                    relation_radio = gr.Radio(
                        choices=[C.LIKED_STRING, C.DISLIKED_STRING],
                        value=C.LIKED_STRING,
                        label="Add as",
                    )
                    with gr.Row():
                        add_btn = gr.Button("Add to PKG")
                        reset_btn = gr.Button("Reset PKG")
                    evolve_status = gr.Markdown("")
            with gr.Column(scale=1):
                request_box = gr.Textbox(
                    value=C.REQUEST_STRING,
                    label="Your request to the recommender",
                    lines=2,
                )
                run_btn = gr.Button("Get Recommendation", variant="primary")
                recs_view = gr.Markdown(label="Recommendations")
                with gr.Accordion("Full model response", open=False):
                    raw_view = gr.Textbox(label="Model output", lines=10)

        selector.change(
            on_select,
            inputs=selector,
            outputs=[profile_state, pkg_view, jsonld_view, evolve_status],
        )
        add_btn.click(
            on_add,
            inputs=[profile_state, movie_box, relation_radio],
            outputs=[profile_state, pkg_view, jsonld_view, evolve_status, movie_box],
        )
        reset_btn.click(
            on_reset,
            inputs=profile_state,
            outputs=[profile_state, pkg_view, jsonld_view, evolve_status],
        )
        run_btn.click(
            on_recommend,
            inputs=[profile_state, request_box],
            outputs=[recs_view, raw_view],
        )

    return demo


def main():
    parser = argparse.ArgumentParser(description="FedTREK-LM interactive demo.")
    parser.add_argument(
        "--base_model_path",
        type=str,
        default=os.environ.get("BASE_MODEL_PATH", "Qwen/Qwen3-0.6B"),
    )
    parser.add_argument(
        "--lora_path",
        type=str,
        default=os.environ.get("LORA_PATH"),
        help="Path to the trained federated LoRA adapter (local dir or HF repo id).",
    )
    parser.add_argument("--server_name", type=str, default="127.0.0.1")
    parser.add_argument("--server_port", type=int, default=7860)
    parser.add_argument(
        "--share", action="store_true", help="Create a public Gradio share link."
    )
    args = parser.parse_args()

    print(f"Loading model: base={args.base_model_path} lora={args.lora_path}")
    recommender = Recommender(args.base_model_path, args.lora_path)

    demo = build_ui(recommender)
    demo.launch(
        server_name=args.server_name, server_port=args.server_port, share=args.share
    )


if __name__ == "__main__":
    main()
