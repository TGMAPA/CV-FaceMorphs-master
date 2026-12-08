from argparse import Namespace
from pathlib import Path
from scipy.spatial import distance
import numpy as np
import faulthandler
faulthandler.enable()

from src.face_morphing.libs import LIB_DeepFace, LIB_MorphGAN
from src.face_morphing.pipeline.MorphEvaluator import MorphEvaluator

# File paths
parent_1_file_path = "data/test_data/Sb2.png"
parent_2_file_path = "data/test_data/Sb1.png"
morph_output_file_path = "morph_tester_eval.png"
morph_alpha = 0.5
plots_dir = Path("morph_qa_plots")
plots_dir.mkdir(parents=True, exist_ok=True)

# Generate morph
params = Namespace(
    Sb1=parent_1_file_path,
    Sb2=parent_2_file_path,
    Morph=morph_output_file_path,
    Alpha=morph_alpha,
)
LIB_MorphGAN.MorphFace(params)

# Generate embeddings for both parents and the generated morph
embeddings = []
for file_path in [parent_1_file_path, parent_2_file_path, morph_output_file_path]:
    status, output = LIB_DeepFace.GenerateEmbeddingFromImage(
        input_path=file_path,
        model="Facenet512",
        detector_backend="skip",
    )
    if status and output:
        vec = output[0]["embedding"] if isinstance(output, list) else output["embedding"]
        embeddings.append(np.asarray(vec, dtype=np.float64))
    else:
        raise RuntimeError(f"Failed to generate embedding for: {file_path}")

p1, p2, morph = embeddings[0], embeddings[1], embeddings[2]

# Evaluate morph quality using cosine distance explicitly
metrics_cosine = MorphEvaluator.compute_morph_QA_metric(
    parent_emb_1=p1,
    parent_emb_2=p2,
    morph_emb=morph,
    metric=distance.cosine,
    normalize=False,
)
print("Cosine QA metrics:", metrics_cosine)

# Optional comparison metrics
metrics_euclidean = MorphEvaluator.compute_morph_QA_metric(
    parent_emb_1=p1,
    parent_emb_2=p2,
    morph_emb=morph,
    metric=distance.euclidean,
    normalize=True,
)
metrics_cityblock = MorphEvaluator.compute_morph_QA_metric(
    parent_emb_1=p1,
    parent_emb_2=p2,
    morph_emb=morph,
    metric=distance.cityblock,
    normalize=False,
)
print("Normalized Euclidean QA metrics:", metrics_euclidean)
print("Manhattan (cityblock) QA metrics:", metrics_cityblock)

# Pair geometry plots (2D and 3D) with cosine metric annotations
MorphEvaluator.plot_morph_pair_geometry(
    parent_emb_1=p1,
    parent_emb_2=p2,
    morph_emb=morph,
    dims=2,
    reducer="pca",
    metric=distance.cosine,
    precomputed_metrics=metrics_cosine,
    labels={"p1": "Parent 1 (Sb2)", "p2": "Parent 2 (Sb1)", "morph": f"Morph (alpha={morph_alpha})"},
    parent_1_img_path=parent_1_file_path,
    parent_2_img_path=parent_2_file_path,
    morph_img_path=morph_output_file_path,
    save_path=str(plots_dir / "morph_pair_2d_cosine.png"),
    show=False,
)

MorphEvaluator.plot_morph_pair_geometry(
    parent_emb_1=p1,
    parent_emb_2=p2,
    morph_emb=morph,
    dims=3,
    reducer="pca",
    metric=distance.cosine,
    precomputed_metrics=metrics_cosine,
    labels={"p1": "Parent 1 (Sb2)", "p2": "Parent 2 (Sb1)", "morph": f"Morph (alpha={morph_alpha})"},
    parent_1_img_path=parent_1_file_path,
    parent_2_img_path=parent_2_file_path,
    morph_img_path=morph_output_file_path,
    save_path=str(plots_dir / "morph_pair_2d_cosine.png"),
    show=False,
)

# Smoke test for batch/cluster plot using a single sample record
cluster_records = [
    {
        "id": "Sb2_x_Sb1_a05",
        "cluster": "test_cluster_0",
        "parent_1": p1,
        "parent_2": p2,
        "morph": morph,
        "metrics": metrics_cosine,
    }
]
_, _, summary_df = MorphEvaluator.plot_cluster_morphs_geometry(
    records=cluster_records,
    dims=2,
    reducer="pca",
    metric=distance.cosine,
    color_by="cluster",
    save_path=str(plots_dir / "cluster_morphs_2d_cosine.png"),
    show=False,
)
print("Summary DataFrame:\n", summary_df)
