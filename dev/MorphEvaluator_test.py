from argparse import Namespace
from pathlib import Path
from scipy.spatial import distance
import numpy as np
import faulthandler, datetime
faulthandler.enable()

from src.face_morphing.libs import LIB_DeepFace, LIB_MorphGAN
from src.face_morphing.pipeline.MorphEvaluator import MorphEvaluator


def exec_morph_evalutor_test(
        parent_1_file_path = "data/test_data/Sb2.png",
        parent_2_file_path = "data/test_data/Sb1.png",
        morph_output_file_path = "morph_tester_eval.png",
        morph_alpha = 0.5,
        encoder_model="Facenet512",
        reducer="pca",
        exp_title = "1"
    ):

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
            model=encoder_model,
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
        reducer=reducer,
        metric=distance.cosine,
        precomputed_metrics=metrics_cosine,
        labels={"p1": "Parent 1 (Sb2)", "p2": "Parent 2 (Sb1)", "morph": f"Morph (alpha={morph_alpha})"},
        parent_1_img_path=parent_1_file_path,
        parent_2_img_path=parent_2_file_path,
        morph_img_path=morph_output_file_path,
        save_path=str(plots_dir / f"{exp_title}_morph_pair_2d_cosine.png"),
        show=False,
    )

    MorphEvaluator.plot_morph_pair_geometry(
        parent_emb_1=p1,
        parent_emb_2=p2,
        morph_emb=morph,
        dims=3,
        reducer=reducer,
        metric=distance.cosine,
        precomputed_metrics=metrics_cosine,
        labels={"p1": "Parent 1 (Sb2)", "p2": "Parent 2 (Sb1)", "morph": f"Morph (alpha={morph_alpha})"},
        parent_1_img_path=parent_1_file_path,
        parent_2_img_path=parent_2_file_path,
        morph_img_path=morph_output_file_path,
        save_path=str(plots_dir / f"{exp_title}_morph_pair_3d_cosine.png"),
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
        save_path=str(plots_dir / f"{exp_title}_cluster_morphs_2d_cosine.png"),
        show=False,
    )
    print("Summary DataFrame:\n", summary_df)


def main():
    for alpha in [0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9]:
        exec_morph_evalutor_test(
            parent_1_file_path = "data/test_data/img5.jpg",
            parent_2_file_path = "data/test_data/img10.jpg",
            morph_output_file_path = "morph_tester_eval.png",
            morph_alpha = alpha,
            encoder_model="Facenet512",
            reducer="pca",
            exp_title = "morph_alpha"+str(alpha)
        )

if __name__ == "__main__":
    start = datetime.datetime.now()
    print("\n" + "\033[0;31m" + "[start] " + str(start) + "\033[0m" + "\n");
    main();
    end = datetime.datetime.now()
    print("\n" + "\033[0;31m" + "[end] "+ str(end) + "\033[0m" + "\n");

    exectime= end - start
    print("Exectime: ",exectime.total_seconds() )
