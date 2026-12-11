from pathlib import Path
import numpy as np
import tensorflow as tf
import gradio as gr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"
CLASS_NAMES = ["COVID19", "NORMAL", "PNEUMONIA"]

MODEL_PATHS = {
    "MobileNetV2": MODEL_DIR / "mobilenetv2_finetuned_best.keras",
    "DenseNet121": MODEL_DIR / "densenet121_finetuned_best.keras",
    "ResNet50": MODEL_DIR / "resnet50_finetuned_best.keras",
}

TEMPERATURE = 0.5413856
ENTROPY_THRESHOLD = 0.3307488
MC_DROPOUT_PASSES = 30

MODEL_CONFIG = {
    "MobileNetV2": {"backbone": "mobilenetv2_1.00_224", "target": "Conv_1"},
    "DenseNet121": {"backbone": "densenet121", "target": "conv5_block16_2_conv"},
    "ResNet50": {"backbone": "resnet50", "target": "conv5_block3_3_conv"},
}

# Previously recorded results from the original research evaluation.
# These are historical evaluation metrics, not results from uploaded images.
RESEARCH_METRICS = {
    "MobileNetV2": {"accuracy": 95.65, "macro_f1": 0.9573},
    "DenseNet121": {"accuracy": 94.49, "macro_f1": 0.9453},
    "ResNet50": {"accuracy": 96.43, "macro_f1": 0.9661},
    "Ensemble": {"accuracy": 96.66, "macro_f1": 0.9672},
}

from tensorflow.keras.applications.densenet import preprocess_input as densenet_preprocess
from tensorflow.keras.applications.resnet50 import preprocess_input as resnet_preprocess


def load_models():
    missing = [str(p) for p in MODEL_PATHS.values() if not p.is_file()]
    if missing:
        raise FileNotFoundError(
            "Missing model file(s):\n" + "\n".join(missing) +
            "\n\nPlace all three .keras files in the project's models/ folder."
        )

    return {
        "MobileNetV2": tf.keras.models.load_model(
            MODEL_PATHS["MobileNetV2"], compile=False
        ),
        "DenseNet121": tf.keras.models.load_model(
            MODEL_PATHS["DenseNet121"],
            custom_objects={"preprocess_input": densenet_preprocess},
            compile=False,
            safe_mode=False,
        ),
        "ResNet50": tf.keras.models.load_model(
            MODEL_PATHS["ResNet50"],
            custom_objects={"preprocess_input": resnet_preprocess},
            compile=False,
            safe_mode=False,
        ),
    }


print("Loading the three trained models...")
models = load_models()
print("All models loaded.")


def model_forward_with_dropout(model, batch):
    """Run the top-level model with only its top-level Dropout layer active.

    Every other layer, including the pretrained backbone and BatchNorm layers,
    remains in inference mode. No model weights or BatchNorm statistics are updated.
    """
    x = batch
    for layer in model.layers:
        if isinstance(layer, tf.keras.layers.InputLayer):
            continue
        if isinstance(layer, tf.keras.layers.Dropout):
            x = layer(x, training=True)
        else:
            x = layer(x, training=False)
    return x


def prepare_image(image):
    image = image.convert("RGB").resize((224, 224))
    arr = np.asarray(image, dtype=np.float32)[None, ...]
    return image, tf.convert_to_tensor(arr)


def predict_ensemble(image):
    image, batch = prepare_image(image)

    individual = {
        name: model(batch, training=False).numpy()[0]
        for name, model in models.items()
    }
    raw = np.mean(list(individual.values()), axis=0)

    calibrated = np.power(np.clip(raw, 1e-12, 1.0), 1.0 / TEMPERATURE)
    calibrated /= np.sum(calibrated)

    entropy = -np.sum(raw * np.log(np.clip(raw, 1e-12, 1.0)))
    pred_idx = int(np.argmax(raw))

    return {
        "individual": individual,
        "raw": raw,
        "calibrated": calibrated,
        "predicted_class": CLASS_NAMES[pred_idx],
        "entropy": float(entropy),
        "accepted": bool(entropy <= ENTROPY_THRESHOLD),
        "predicted_index": pred_idx,
    }


def mc_dropout_analysis(batch, passes=MC_DROPOUT_PASSES):
    """Estimate dropout-based uncertainty for each model and their mean ensemble."""
    all_samples = {}
    for name, model in models.items():
        samples = []
        for _ in range(passes):
            probs = model_forward_with_dropout(model, batch).numpy()[0]
            samples.append(probs)
        all_samples[name] = np.asarray(samples)

    # Average corresponding stochastic passes across the three models.
    ensemble_samples = np.mean(
        np.stack([all_samples[name] for name in models], axis=0), axis=0
    )

    mean_probs = ensemble_samples.mean(axis=0)
    predictive_entropy = -np.sum(
        mean_probs * np.log(np.clip(mean_probs, 1e-12, 1.0))
    )
    sample_entropies = -np.sum(
        ensemble_samples * np.log(np.clip(ensemble_samples, 1e-12, 1.0)),
        axis=1,
    )
    expected_entropy = float(np.mean(sample_entropies))
    mutual_information = float(max(0.0, predictive_entropy - expected_entropy))
    std_probs = ensemble_samples.std(axis=0)

    return {
        "samples": ensemble_samples,
        "mean": mean_probs,
        "std": std_probs,
        "predictive_entropy": float(predictive_entropy),
        "expected_entropy": expected_entropy,
        "mutual_information": mutual_information,
        "per_model": all_samples,
    }


def generate_gradcam(image, model_name, class_index):
    model = models[model_name]
    cfg = MODEL_CONFIG[model_name]
    image, tensor = prepare_image(image)

    backbone = model.get_layer(cfg["backbone"])
    target_layer = backbone.get_layer(cfg["target"])
    feature_extractor = tf.keras.Model(
        inputs=backbone.inputs,
        outputs=[target_layer.output, backbone.output],
    )

    with tf.GradientTape() as tape:
        x = tensor
        conv_features = None
        for layer in model.layers:
            if isinstance(layer, tf.keras.layers.InputLayer):
                continue
            if layer is backbone:
                conv_features, x = feature_extractor(x, training=False)
            else:
                x = layer(x, training=False)
        class_score = x[:, class_index]

    gradients = tape.gradient(class_score, conv_features)
    weights = tf.reduce_mean(gradients, axis=(1, 2), keepdims=True)
    heatmap = tf.reduce_sum(weights * conv_features, axis=-1)
    heatmap = tf.maximum(heatmap, 0)
    heatmap = heatmap[0]
    heatmap /= tf.reduce_max(heatmap) + 1e-10

    return heatmap.numpy()


def make_gradcam_image(image, model_name, class_index):
    heatmap = generate_gradcam(image, model_name, class_index)
    original = image.convert("RGB").resize((224, 224))
    heatmap_img = Image.fromarray(np.uint8(255 * heatmap)).resize(
        (224, 224), Image.Resampling.BILINEAR
    )
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.imshow(original)
    ax.imshow(np.asarray(heatmap_img), cmap="jet", alpha=0.45, vmin=0, vmax=255)
    ax.set_title(f"{model_name} Grad-CAM")
    ax.axis("off")
    fig.tight_layout()
    fig.canvas.draw()
    output = np.asarray(fig.canvas.buffer_rgba())[:, :, :3]
    plt.close(fig)
    return Image.fromarray(output)


def make_probability_plot(raw, calibrated):
    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(len(CLASS_NAMES))
    width = 0.36
    ax.bar(x - width / 2, raw, width, label="Raw ensemble")
    ax.bar(x + width / 2, calibrated, width, label="Temperature-scaled")
    ax.set_xticks(x, CLASS_NAMES)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Probability")
    ax.set_title("Raw vs temperature-scaled probabilities for this image")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    return fig


def make_mc_plot(mc):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    samples = mc["samples"]
    for i, label in enumerate(CLASS_NAMES):
        axes[0].plot(
            np.arange(1, len(samples) + 1),
            samples[:, i],
            marker=".",
            linewidth=1.2,
            label=label,
        )
    axes[0].set_xlabel("MC Dropout pass")
    axes[0].set_ylabel("Predicted probability")
    axes[0].set_title("Ensemble probability across stochastic passes")
    axes[0].set_ylim(0, 1.05)
    axes[0].legend()
    axes[0].grid(alpha=0.25)

    axes[1].bar(CLASS_NAMES, mc["std"])
    axes[1].set_ylabel("Standard deviation")
    axes[1].set_title("Probability variation across passes")
    axes[1].grid(axis="y", alpha=0.25)
    fig.tight_layout()
    return fig


def run_demo(image):
    if image is None:
        return ({}, {}, {}, {}, {}, None, None, None, None, None,
                "Please upload a chest X-ray.", "")

    result = predict_ensemble(image)
    _, batch = prepare_image(image)
    mc = mc_dropout_analysis(batch)

    to_dict = lambda values: {
        label: float(value) for label, value in zip(CLASS_NAMES, values)
    }

    mobile = to_dict(result["individual"]["MobileNetV2"])
    dense = to_dict(result["individual"]["DenseNet121"])
    resnet = to_dict(result["individual"]["ResNet50"])
    raw = to_dict(result["raw"])
    calibrated = to_dict(result["calibrated"])

    cams = [
        make_gradcam_image(image, name, result["predicted_index"])
        for name in ["MobileNetV2", "DenseNet121", "ResNet50"]
    ]

    if result["accepted"]:
        decision = (
            "ACCEPTED by the research selective-prediction rule\n"
            f"Predicted class: {result['predicted_class']}\n"
            f"Raw ensemble entropy: {result['entropy']:.5f}\n"
            f"Threshold: {ENTROPY_THRESHOLD:.7f}"
        )
    else:
        decision = (
            "ABSTAINED — UNCERTAIN PREDICTION\n"
            f"Highest-probability class: {result['predicted_class']}\n"
            f"Raw ensemble entropy: {result['entropy']:.5f}\n"
            f"Threshold: {ENTROPY_THRESHOLD:.7f}\n"
            "Do not treat this output as a diagnosis."
        )

    mc_summary = (
        f"MC Dropout passes: {MC_DROPOUT_PASSES}\n"
        f"Mean MC ensemble probabilities: {to_dict(mc['mean'])}\n"
        f"Predictive entropy: {mc['predictive_entropy']:.5f}\n"
        f"Expected entropy: {mc['expected_entropy']:.5f}\n"
        f"Epistemic uncertainty (mutual information): {mc['mutual_information']:.5f}\n"
        f"Probability standard deviations: {to_dict(mc['std'])}\n\n"
        "MC Dropout is applied to the trained classifier-head dropout layers only. "
        "This is a stochastic uncertainty estimate, not a calibrated clinical risk."
    )

    return (
        mobile, dense, resnet, raw, calibrated,
        cams[0], cams[1], cams[2],
        make_probability_plot(result["raw"], result["calibrated"]),
        make_mc_plot(mc),
        decision, mc_summary
    )


def make_research_metrics_plot(metric):
    names = list(RESEARCH_METRICS.keys())
    values = [RESEARCH_METRICS[name][metric] for name in names]
    if metric == "accuracy":
        values = [v / 100 for v in values]
        ylabel = "Accuracy"
        title = "Original research evaluation — accuracy"
        ylim = (0, 1.05)
    else:
        ylabel = "Macro F1"
        title = "Original research evaluation — Macro F1"
        ylim = (0, 1.05)

    fig, ax = plt.subplots(figsize=(8, 4))
    bars = ax.bar(names, values)
    ax.set_ylim(*ylim)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.25)
    ax.bar_label(
        bars,
        labels=[
            f"{v * 100:.2f}%" if metric == "accuracy" else f"{v:.4f}"
            for v in ([RESEARCH_METRICS[n][metric] / 100 for n in names]
                      if metric == "accuracy" else values)
        ],
        padding=3,
    )
    fig.tight_layout()
    return fig


def make_objective_comparison_plot(metric):
    """
    Compare the strongest individual model (before ensemble objective)
    with the ensemble (after ensemble objective), using only the
    previously recorded internal held-out evaluation metrics.

    This is a model-to-model comparison, not a claim of a temporal or
    causal improvement.
    """
    baseline_name = max(
        RESEARCH_METRICS,
        key=lambda name: RESEARCH_METRICS[name][metric]
        if name != "Ensemble" else float("-inf")
    )
    baseline_value = RESEARCH_METRICS[baseline_name][metric]
    ensemble_value = RESEARCH_METRICS["Ensemble"][metric]

    if metric == "accuracy":
        values = [baseline_value, ensemble_value]
        labels = [f"{baseline_value:.2f}%", f"{ensemble_value:.2f}%"]
        ylabel = "Accuracy (%)"
        title = "Internal test accuracy: best individual model vs ensemble"
        delta_text = f"Change: {ensemble_value - baseline_value:+.2f} percentage points"
    else:
        values = [baseline_value, ensemble_value]
        labels = [f"{baseline_value:.4f}", f"{ensemble_value:.4f}"]
        ylabel = "Macro F1"
        title = "Internal test Macro F1: best individual model vs ensemble"
        delta_text = f"Change: {ensemble_value - baseline_value:+.4f}"

    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(
        [f"Before: {baseline_name}", "After: Ensemble"],
        values
    )
    lower = min(values) - (0.01 if metric == "accuracy" else 0.005)
    upper = max(values) + (0.01 if metric == "accuracy" else 0.005)
    ax.set_ylim(max(0, lower), min(100 if metric == "accuracy" else 1.05, upper))
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.bar_label(bars, labels=labels, padding=4)
    ax.text(
        0.5, 0.92, delta_text,
        transform=ax.transAxes, ha="center", va="top",
        fontsize=10
    )
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    return fig


with gr.Blocks(theme=gr.themes.Soft(), title="Chest X-ray Research Demonstration") as demo:
    gr.Markdown(
        "# Chest X-ray Diagnosis — Research Demonstration\n"
        "### Uncertainty-Aware Deep Ensemble\n"
        "**MobileNetV2 + DenseNet121 + ResNet50**  \n"
        "Equal-weight soft voting · Temperature scaling · MC Dropout · "
        "Entropy-based selective prediction · Grad-CAM\n\n"
        "> **Research use only.** This is not a clinically validated diagnostic "
        "tool and must not be used to make medical decisions."
    )

    with gr.Tabs():
        with gr.Tab("X-ray Analysis"):
            with gr.Row():
                with gr.Column():
                    image_input = gr.Image(type="pil", label="Upload chest X-ray")
                    predict_button = gr.Button("Analyse X-ray", variant="primary")
                with gr.Column():
                    decision_output = gr.Textbox(label="Selective prediction decision", lines=5)

            gr.Markdown("## Individual model probabilities")
            with gr.Row():
                mobile_output = gr.Label(label="MobileNetV2")
                dense_output = gr.Label(label="DenseNet121")
                resnet_output = gr.Label(label="ResNet50")

            gr.Markdown("## Ensemble probabilities")
            with gr.Row():
                raw_output = gr.Label(label="Raw ensemble")
                calibrated_output = gr.Label(label="Temperature-calibrated probabilities")
            calibration_plot = gr.Plot(label="Per-image raw vs calibrated probabilities")

            gr.Markdown("## MC Dropout uncertainty")
            gr.Markdown(
                f"Each model's classifier-head dropout layer is activated for "
                f"{MC_DROPOUT_PASSES} stochastic passes. Backbone and other layers "
                "remain in inference mode."
            )
            mc_plot = gr.Plot(label="MC Dropout probability variation")
            mc_summary_output = gr.Textbox(label="MC Dropout uncertainty summary", lines=7)

            gr.Markdown("## Grad-CAM visualisations")
            gr.Markdown(
                "Heatmaps visualise regions contributing to the selected class score. "
                "They are not proof of clinically meaningful focus."
            )
            with gr.Row():
                mobile_cam = gr.Image(label="MobileNetV2 Grad-CAM")
                dense_cam = gr.Image(label="DenseNet121 Grad-CAM")
                resnet_cam = gr.Image(label="ResNet50 Grad-CAM")

            predict_button.click(
                fn=run_demo,
                inputs=image_input,
                outputs=[
                    mobile_output, dense_output, resnet_output,
                    raw_output, calibrated_output,
                    mobile_cam, dense_cam, resnet_cam,
                    calibration_plot, mc_plot, decision_output, mc_summary_output,
                ],
            )

        with gr.Tab("Research Objectives & Achievements"):
            gr.Markdown(
                "## Internal-data research objective: ensemble performance\\n"
                "This comparison uses the previously recorded internal held-out "
                "evaluation metrics in this project. The 'before' value is the "
                "strongest individual model; the 'after' value is the ensemble. "
                "This is a comparison between model configurations, not proof "
                "of a temporal or causal change."
            )

            with gr.Row():
                objective_accuracy_plot = gr.Plot(
                    value=make_objective_comparison_plot("accuracy"),
                    label="Objective comparison — accuracy"
                )
                objective_f1_plot = gr.Plot(
                    value=make_objective_comparison_plot("macro_f1"),
                    label="Objective comparison — Macro F1"
                )

            gr.Markdown(
                "## Full internal model comparison"
            )
            with gr.Row():
                accuracy_plot = gr.Plot(
                    value=make_research_metrics_plot("accuracy"),
                    label="Internal held-out accuracy by model"
                )
                f1_plot = gr.Plot(
                    value=make_research_metrics_plot("macro_f1"),
                    label="Internal held-out Macro F1 by model"
                )

            gr.Markdown(
                "## Other research components — evidence available in this interface\\n"
                "- **Temperature scaling:** implemented with temperature "
                f"`{TEMPERATURE}`. The uploaded interface does not include the "
                "per-image test probabilities needed to calculate before/after "
                "ECE, NLL, or a reliability diagram. No calibration improvement "
                "is claimed here.\\n"
                "- **Entropy-based selective prediction:** implemented with raw "
                f"entropy threshold `{ENTROPY_THRESHOLD}`. The full test-set "
                "coverage and selective-risk data are not included in this file, "
                "so no risk–coverage curve or accuracy-after-abstention figure "
                "is fabricated.\\n"
                "- **MC Dropout:** implemented for "
                f"`{MC_DROPOUT_PASSES}` stochastic passes per uploaded image. "
                "The per-image plot is an uncertainty illustration, not a "
                "test-set performance comparison.\\n"
                "- **Grad-CAM:** implemented for all three models. This file "
                "does not contain quantitative localisation annotations or "
                "scores, so no localisation-improvement graph is claimed.\\n"
                "\\n"
                "**Data boundary:** These research charts use only the recorded "
                "internal evaluation metrics already present in this application. "
                "No external dataset or external-validation result is used."
            )


    gr.Markdown(
        "---\n"
        "### Research configuration\n"
        f"- Probability temperature: `{TEMPERATURE}`\n"
        f"- Raw-entropy abstention threshold: `{ENTROPY_THRESHOLD}`\n"
        f"- MC Dropout passes per model: `{MC_DROPOUT_PASSES}`\n"
        "- Selective decision is based on raw ensemble probabilities.\n"
        "- Grad-CAM target is the highest-probability raw ensemble class.\n"
        "- Classes: COVID19, NORMAL, PNEUMONIA.\n\n"
        "**Research use only — not for clinical diagnosis or treatment decisions.**"
    )


if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=7860, share=False)
