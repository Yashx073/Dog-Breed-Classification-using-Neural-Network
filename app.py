"""Run the local photo lab with `streamlit run app.py`."""

from __future__ import annotations

import hashlib
import logging
from html import escape

import streamlit as st

from classifier import (
    LABELS_PATH, MODEL_PATH, ROOT, SAMPLE, BuiltInClassifier, Prediction,
    TrainedClassifier, read_photo,
)

LOG = logging.getLogger(__name__)
BUILTIN = "Built-in · SqueezeNet"
TRAINED = "Locally trained · MobileNetV2"


@st.cache_resource(show_spinner=False, max_entries=3)
def load_classifier(choice: str, version: tuple):
    return TrainedClassifier() if choice == TRAINED else BuiltInClassifier()


def score_text(score: float) -> str:
    return "<0.1%" if 0 < score < 0.001 else f"{score:.1%}"


def display_name(label: str) -> str:
    return escape(label[:1].upper() + label[1:])


def show_prediction(result: Prediction, model) -> None:
    breed, score = result.matches[0]
    if not result.dog_is_top_class:
        st.warning("The model’s strongest match is outside its dog breeds. Try a closer photo of one dog.")
    category = "Closest breed" if not result.dog_is_top_class else "Top breed match"
    st.html(f"""
        <section class="winner">
          <div class="eyebrow"><span class="spark">✦</span> {category}</div>
          <h2>{display_name(breed)}</h2>
          <div class="winner-score">{escape(score_text(score))} <span>model score</span></div>
        </section>
    """)
    rows = []
    for rank, (label, value) in enumerate(result.matches[1:], 2):
        rows.append(f"""
            <li><span class="rank">{rank:02}</span>
            <div class="match"><div class="match-line"><span>{display_name(label)}</span>
            <span class="percent">{escape(score_text(value))}</span></div>
            <div class="track"><i style="width:{value * 100:.4f}%"></i></div></div></li>
        """)
    if rows:
        st.html('<h3 class="subheading">Other matches</h3><ol class="matches" start="2">'
                + "".join(rows) + "</ol>")
    st.caption(f"{model.name}  ·  {len(model.labels)} breed labels")


def main() -> None:
    st.set_page_config(page_title="Houndbook · Breed identifier", page_icon="🐾", layout="wide")
    st.html(f"<style>{(ROOT / 'style.css').read_text(encoding='utf-8')}</style>")
    has_pair = MODEL_PATH.is_file() and LABELS_PATH.is_file()
    brand, settings = st.columns([3, 1], vertical_alignment="center")
    with brand:
        st.html("""
            <div class="brand"><span class="brand-icon" aria-hidden="true">
            <i></i><i></i><i></i><i></i><b></b></span>Houndbook</div>
        """)
    with settings, st.container(horizontal_alignment="right"):
        with st.popover("Model settings", icon=":material/tune:"):
            choice = st.radio("Prediction model", [TRAINED, BUILTIN] if has_pair else [BUILTIN])
            if has_pair:
                st.caption("Your local model and labels are available.")
            elif MODEL_PATH.exists() or LABELS_PATH.exists():
                st.warning("The local model needs both dog_breed_model.keras and dog_breeds.npy.")
            else:
                st.caption("Run the training workflow to add your own MobileNetV2 model.")
            st.caption("The built-in model scores 1,000 ImageNet classes. The results show its highest-scoring dog breeds.")
    st.html("""
        <header class="intro"><h1>Breed identifier<span>.</span></h1>
        <p>Explore a sample or upload a dog photo to find its closest breed matches.</p></header>
    """)
    photo_col, match_col = st.columns([1.14, 1], gap="medium")
    with photo_col, st.container(border=True, key="photo_card"):
        st.html('<h2 class="card-title"><span class="viewfinder" aria-hidden="true"></span> Photo input</h2>')
        upload = st.file_uploader("Upload a photo", type=["jpg", "jpeg", "png"],
                                  label_visibility="collapsed")
        data = upload.getvalue() if upload is not None else SAMPLE.read_bytes()
        try:
            photo, kind = read_photo(data)
        except ValueError as exc:
            st.error(str(exc))
            with match_col:
                st.info("Choose a readable photo to see breed matches.")
            return
        preview = photo.copy()
        preview.thumbnail((1100, 760))
        st.image(preview, width=1100, output_format="JPEG")
        name = escape(upload.name) if upload is not None else "Sample photograph"
        st.html(f'<div class="photo-meta"><strong>{name}</strong>'
                f'<span>{kind} &nbsp;·&nbsp; {photo.width} × {photo.height}</span></div>')

    with match_col, st.container(border=True, key="result_card"):
        st.html('<h2 class="card-title"><span class="pulse" aria-hidden="true"></span> Breed analysis</h2>')
        try:
            version = tuple(p.stat().st_mtime_ns for p in (MODEL_PATH, LABELS_PATH)) if choice == TRAINED else ()
            cache_key = (choice, version, hashlib.sha256(data).digest())
            with st.spinner("Identifying breeds…"):
                model = load_classifier(choice, version)
                if st.session_state.get("photo_key") != cache_key:
                    st.session_state.matches = model.predict(photo)
                    st.session_state.photo_key = cache_key
            show_prediction(st.session_state.matches, model)
        except Exception:
            LOG.exception("Breed analysis failed for %s", choice)
            hint = ("Install requirements-training.txt and check that your saved files belong together. "
                    "You can also select the built-in model in Model settings."
                    if choice == TRAINED else "Check that the bundled ONNX model and labels are present in assets/.")
            st.error(f"Could not run this model. {hint}")

    with st.expander("How to read the results", icon=":material/info:"):
        st.write("Each score is the model’s estimate for a label. Similar-looking breeds and mixed-breed dogs can produce several close matches. The scores cannot establish ancestry.")
        st.write("Use a sharp, well-lit photo with one dog near the center. Removing an upload returns to the sample photograph.")
        st.caption("Sample photograph by Dirk Vorderstraße, resized for this app. "
                   "[Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Golden_Retriever_Carlos_(10581910556).jpg) · "
                   "[CC BY 2.0](https://creativecommons.org/licenses/by/2.0/)")


if __name__ == "__main__":
    main()
