# Libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from PIL import Image
from scipy.spatial import distance
from typing import Callable, Dict, List, Literal, Optional, Sequence, Tuple

# Modules
from face_morphing.libs import LIB_MorphGAN # LIB_FaceMorph
from src.face_morphing.pipeline.Embeddings_Dim_Reduction import project_points_to_dims



# Sunday 29 Nov 14:08:35 GMT by MAPA
# Evaluates face morph quality in embedding space across configurable distance
# metrics (defaulting to cosine distance) and geometric trajectory indicators.
class MorphEvaluator:
    
    # Sunday 29 Nov 14:08:35 GMT by MAPA
    # Convert an embedding to a 1D float64 NumPy array and optionally L2-normalize it for geometric operations (euclidean, etc.).
    def prepare_embedding(emb: np.ndarray, normalize: bool = False) -> np.ndarray:
        vec = np.asarray(emb, dtype=np.float64).ravel()
        if normalize:
            norm = np.linalg.norm(vec)
            if norm > 0.0:
                vec = vec / norm
        return vec

    # Mondya 7 Dec 18:03:25 GMT by MAPA
    @staticmethod
    def _load_rgb_image(img_path: Optional[str]) -> Optional[np.ndarray]:
        if not img_path:
            return None
        try:
            with Image.open(img_path) as img:
                return np.asarray(img.convert("RGB"))
        except Exception:
            return None

    # Mondya 7 Dec 18:03:25 GMT by MAPA
    # Render parent/morph reference thumbnails in a 3-column bottom strip.
    @staticmethod
    def _render_reference_strip(fig: plt.Figure, gs_bottom, items: List[Tuple[Optional[str], str, str]]) -> None:
        sub_gs = gs_bottom.subgridspec(1, len(items), wspace=0.25)
        for idx, (img_path, title, edge_color) in enumerate(items):
            ax_img = fig.add_subplot(sub_gs[0, idx])
            rgb = MorphEvaluator._load_rgb_image(img_path)
            if rgb is not None:
                ax_img.imshow(rgb)
            else:
                ax_img.text(
                    0.5,
                    0.5,
                    "No image",
                    ha="center",
                    va="center",
                    fontsize=9,
                    color="#666666",
                )
            ax_img.set_title(title, fontsize=9, fontweight="bold", color=edge_color, pad=4)
            ax_img.set_xticks([])
            ax_img.set_yticks([])
            for spine in ax_img.spines.values():
                spine.set_edgecolor(edge_color)
                spine.set_linewidth(2.0)

    # =====================================================
    # ---  Morph QA evaluation metric's implementation  ---
    # =====================================================
    
    # Sunday 29 Nov 14:08:35 GMT by MAPA
    # Compute distance between 2 embeddings in space (both embs have to have the same dimensionality)
    @classmethod
    def compute_2embeddings_distance(cls, emb1: np.ndarray, emb2: np.ndarray, metric: Callable[[np.ndarray, np.ndarray], float] = distance.cosine, normalize: bool = False):
        emb1 = cls.prepare_embedding(emb1, normalize=normalize)
        emb2 = cls.prepare_embedding(emb2, normalize=normalize)
        return float(metric(emb1, emb2))

    # Sunday 29 Nov 14:08:35 GMT by MAPA
    # Compute a multi-metric morph quality assessment in embedding space using a configurable distance function (cosine distance by default)
    @classmethod
    def compute_morph_QA_metric(cls, parent_emb_1: np.ndarray, parent_emb_2: np.ndarray, morph_emb: np.ndarray, metric: Callable[[np.ndarray, np.ndarray], float] = distance.cosine, normalize: bool = False) -> Dict[str, float]:
        # Prepare embeddings
        v_p1 = cls.prepare_embedding(parent_emb_1, normalize=normalize)
        v_p2 = cls.prepare_embedding(parent_emb_2, normalize=normalize)
        v_m = cls.prepare_embedding(morph_emb, normalize=normalize)

        # -- Pairwise distances using the selected metric (cosine by default)
        # Distance d(P1, P2) between the two parent embeddings
        dist_parents = float(metric(v_p1, v_p2)) 

        # Distances d(M, P1) and d(M, P2) from the morph embedding to each parent
        dist_morph_p1 = float(metric(v_m, v_p1))
        dist_morph_p2 = float(metric(v_m, v_p2))
        

        # -- Baseline mean distance to both parents (morph QA score). Mean distance [d(M, P1) + d(M, P2)] / 2 from the morph to both parents.
        morph_qa_score = 0.5 * (dist_morph_p1 + dist_morph_p2)

        """
        relative_mean_distance:
           Ratio morph_qa_score / dist_parents (NaN if dist_parents is near zero).
           - Interpretation: Scale-normalized version of morph_qa_score that
             accounts for how far apart the parents are. For well-behaved
             mid-point morphs under Euclidean/L2 geometry on unit vectors,
             values tend to sit near ~0.5; much larger values suggest the morph
             is pushed outside the neighborhood spanned by the parents.
        """
        # Relative distance normalized by parent-to-parent distance
        relative_mean_distance = (morph_qa_score / dist_parents if dist_parents > 1e-12 else np.nan)

        """
        5. balance_error (imbalance):
           Absolute difference |d(M, P1) - d(M, P2)|.
           - Interpretation: Measures symmetry between the two parents. Values
             close to 0 indicate a balanced blend (especially around alpha = 0.5);
             higher values mean the morph leans more strongly toward one parent
             ("identity dominance" or asymmetric blending).
        """
        # Symmetry / balance between parent 1 and parent 2
        balance_error = abs(dist_morph_p1 - dist_morph_p2)

        """
        6. dist_to_midpoint (under the chosen metric / L2 space):
           Distance between morph_emb and the midpoint vector (P1 + P2) / 2.
           For cosine distance, `cosine_dist_to_midpoint` is also reported using
           `metric` directly between `morph_emb` and `(P1 + P2) / 2`.
           - Interpretation: Measures how closely the morph matches a direct
             average of both parent embeddings. Lower values indicate closer
             alignment with the midpoint between the two parents.
        """
        # Midpoint vector and distance to midpoint using the selected metric
        midpoint = 0.5 * (v_p1 + v_p2)
        dist_to_midpoint = float(metric(v_m, midpoint))


        """
        7. perp_segment_deviation:
           Perpendicular distance from morph_emb to the line segment connecting
           P1 and P2 (computed in normalized/L2 vector space).
           - Interpretation: Measures off-segment / lateral deviation away from the
             direct path between P1 and P2. Near 0 means the morph lies close
             to the segment between the parents; larger values indicate the morph
             detours off the direct line into another region of embedding space.
        """
        # Perpendicular deviation from the P1 -> P2 segment in unit-normalized space
        u_p1 = cls.prepare_embedding(parent_emb_1, normalize=True)
        u_p2 = cls.prepare_embedding(parent_emb_2, normalize=True)
        u_m = cls.prepare_embedding(morph_emb, normalize=True)

        segment = u_p2 - u_p1
        seg_norm_sq = float(np.dot(segment, segment))
        if seg_norm_sq > 1e-12:
            # Clamp projection factor t to [0, 1] so we measure distance to the segment
            t = float(np.clip(np.dot(u_m - u_p1, segment) / seg_norm_sq, 0.0, 1.0))
            closest_pt_on_segment = u_p1 + t * segment
            perp_segment_deviation = float(np.linalg.norm(u_m - closest_pt_on_segment))
        else:
            # Degenerate case where P1 and P2 coincide
            perp_segment_deviation = float(np.linalg.norm(u_m - u_p1))
        
        return {
            "morph_qa_score": morph_qa_score,
            "dist_parents": dist_parents,
            "dist_morph_p1": dist_morph_p1,
            "dist_morph_p2": dist_morph_p2,
            "relative_mean_distance": relative_mean_distance,
            "balance_error": balance_error,
            "dist_to_midpoint": dist_to_midpoint,
            "perp_segment_deviation": perp_segment_deviation,
        }



    # ===========================================================
    # ---  Morph QA evaluation metric's plots implementation  ---
    # ===========================================================
    # Sunday 29 Nov 14:08:35 GMT by MAPA
    # Plot parent_emb1, parent_emb2 and morph_emb in reduced space
    @classmethod
    def plot_morph_pair_geometry(
        cls,
        parent_emb_1: np.ndarray,
        parent_emb_2: np.ndarray,
        morph_emb: np.ndarray,
        dims: Literal[2, 3] = 2,
        reducer: Literal["pca", "umap"] = "pca",
        metric: Callable[[np.ndarray, np.ndarray], float] = distance.cosine,
        normalize: bool = False,
        coords_2d_or_3d: Optional[Dict[str, Sequence[float]]] = None,
        precomputed_metrics: Optional[Dict[str, float]] = None,
        labels: Optional[Dict[str, str]] = None,
        parent_1_img_path: Optional[str] = None,
        parent_2_img_path: Optional[str] = None,
        morph_img_path: Optional[str] = None,
        save_path: Optional[str] = None,
        show: bool = True,
    ) -> Tuple[plt.Figure, plt.Axes, Dict[str, float]]:
        if dims not in (2, 3):
            raise ValueError("dims must be either 2 or 3.")

        metrics = (
            precomputed_metrics
            if precomputed_metrics is not None
            else cls.compute_morph_QA_metric(
                parent_emb_1=parent_emb_1,
                parent_emb_2=parent_emb_2,
                morph_emb=morph_emb,
                metric=metric,
                normalize=normalize,
            )
        )

        if coords_2d_or_3d is not None:
            pts = np.vstack([
                np.asarray(coords_2d_or_3d["p1"], dtype=np.float64),
                np.asarray(coords_2d_or_3d["p2"], dtype=np.float64),
                np.asarray(coords_2d_or_3d["morph"], dtype=np.float64),
            ])
        else:
            raw_pts = np.vstack([
                cls.prepare_embedding(parent_emb_1, normalize=False),
                cls.prepare_embedding(parent_emb_2, normalize=False),
                cls.prepare_embedding(morph_emb, normalize=False),
            ])
            pts = project_points_to_dims(raw_pts, n_components=dims, reducer=reducer)

        p1_pt, p2_pt, m_pt = pts[0], pts[1], pts[2]
        mid_pt = 0.5 * (p1_pt + p2_pt)

        lbl = {
            "p1": "Parent 1",
            "p2": "Parent 2",
            "morph": "Morph",
        }
        if labels:
            lbl.update(labels)

        has_images = any(p is not None for p in (parent_1_img_path, parent_2_img_path, morph_img_path))
        is_3d = dims == 3

        if has_images:
            fig = plt.figure(figsize=(10.5, 9.5) if is_3d else (9.5, 8.8))
            gs = GridSpec(
                2,
                1,
                figure=fig,
                height_ratios=[3.2, 1.35],
                hspace=0.32,
            )
            ax = fig.add_subplot(gs[0, 0], projection="3d" if is_3d else None)
            cls._render_reference_strip(
                fig=fig,
                gs_bottom=gs[1, 0],
                items=[
                    (parent_1_img_path, lbl["p1"], "#1f77b4"),
                    (parent_2_img_path, lbl["p2"], "#ff7f0e"),
                    (morph_img_path, lbl["morph"], "#2ca02c"),
                ],
            )
        else:
            fig = plt.figure(figsize=(10, 7) if is_3d else (9, 6))
            ax = fig.add_subplot(111, projection="3d" if is_3d else None)

        def _plot_segment(a, b, **kwargs):
            if is_3d:
                ax.plot([a[0], b[0]], [a[1], b[1]], [a[2], b[2]], **kwargs)
            else:
                ax.plot([a[0], b[0]], [a[1], b[1]], **kwargs)

        def _annotate_midpoint(a, b, text, color="#222222", offset=(0.0, 0.0, 0.0)):
            c = 0.5 * (a + b)
            if is_3d:
                ax.text(
                    c[0] + offset[0],
                    c[1] + offset[1],
                    c[2] + offset[2],
                    text,
                    fontsize=8.5,
                    color=color,
                    fontweight="bold",
                )
            else:
                ax.text(
                    c[0] + offset[0],
                    c[1] + offset[1],
                    text,
                    fontsize=8.5,
                    color=color,
                    fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=color, alpha=0.85),
                )

        scatter_cfg = [
            (p1_pt, "#1f77b4", "o", 90, lbl["p1"]),
            (p2_pt, "#ff7f0e", "s", 90, lbl["p2"]),
            (m_pt, "#2ca02c", "^", 120, lbl["morph"]),
        ]
        for pt, color, marker, size, name in scatter_cfg:
            if is_3d:
                ax.scatter(pt[0], pt[1], pt[2], c=color, marker=marker, s=size, label=name)
                ax.text(pt[0], pt[1], pt[2], f" {name}", fontsize=9)
            else:
                ax.scatter(pt[0], pt[1], c=color, marker=marker, s=size, label=name, zorder=4)
                ax.annotate(
                    name,
                    (pt[0], pt[1]),
                    textcoords="offset points",
                    xytext=(6, 6),
                    fontsize=9,
                    fontweight="bold",
                )

        _plot_segment(p1_pt, p2_pt, linestyle="--", color="#666666", linewidth=1.5, label="Parent Baseline")
        _plot_segment(m_pt, p1_pt, linestyle="-", color="#1f77b4", linewidth=1.5, alpha=0.85)
        _plot_segment(m_pt, p2_pt, linestyle="-", color="#ff7f0e", linewidth=1.5, alpha=0.85)
        _plot_segment(m_pt, mid_pt, linestyle=":", color="#9467bd", linewidth=1.4, label="To Midpoint")

        _annotate_midpoint(
            p1_pt,
            p2_pt,
            f"d(P1,P2)={metrics['dist_parents']:.4f}\nbalance_err={metrics['balance_error']:.4f}",
            color="#444444",
        )
        _annotate_midpoint(
            m_pt,
            p1_pt,
            f"d(M,P1)={metrics['dist_morph_p1']:.4f}",
            color="#1f77b4",
        )
        _annotate_midpoint(
            m_pt,
            p2_pt,
            f"d(M,P2)={metrics['dist_morph_p2']:.4f}",
            color="#d95f02",
        )

        summary_text = (
            f"morph_qa_score: {metrics['morph_qa_score']:.4f}\n"
            f"balance_error: {metrics['balance_error']:.4f}\n"
            f"rel_mean_dist: {metrics['relative_mean_distance']:.4f}\n"
            f"perp_deviation: {metrics['perp_segment_deviation']:.4f}"
        )
        fig.text(
            0.02,
            0.015,
            summary_text,
            fontsize=8.5,
            family="monospace",
            bbox=dict(boxstyle="round,pad=0.4", fc="#f8f9fa", ec="#cccccc"),
        )

        metric_name = getattr(metric, "__name__", str(metric))
        ax.set_title(f"Morph Pair Geometry ({dims}D) | metric={metric_name}")
        ax.set_xlabel("Dim 1")
        ax.set_ylabel("Dim 2")
        if is_3d:
            ax.set_zlabel("Dim 3")
        ax.legend(loc="upper right")

        bottom_margin = 0.14 if has_images else 0.12
        fig.subplots_adjust(left=0.08, right=0.96, top=0.94, bottom=bottom_margin)

        if save_path:
            fig.savefig(save_path, dpi=300)
        if show:
            plt.show()

        return fig, ax, metrics

    #Tue 02 December 11:35:25 GMT by MAPA
    @classmethod
    def plot_cluster_morphs_geometry(
        cls,
        records: List[Dict],
        dims: Literal[2, 3] = 2,
        reducer: Literal["pca", "umap"] = "pca",
        metric: Callable[[np.ndarray, np.ndarray], float] = distance.cosine,
        normalize: bool = False,
        color_by: Literal["cluster", "balance_error", "morph_qa_score"] = "cluster",
        connect_to_parents: bool = True,
        show_sample_images: bool = False,
        sample_index: int = 0,
        save_path: Optional[str] = None,
        show: bool = True,
    ) -> Tuple[plt.Figure, plt.Axes, pd.DataFrame]:
        """
        Plot multiple morph triplets across a cluster or larger set in 2D or 3D.

        Each item in `records` can provide either:
        - Raw embeddings: {'parent_1': vec, 'parent_2': vec, 'morph': vec, ...}
        - Pre-reduced coordinates (for future JSON integration):
          {'coords': {'p1': [...], 'p2': [...], 'morph': [...]}, ...}
        - Optional 'cluster', 'id', and 'metrics' dict.

        Args:
            records: List of morph record dictionaries.
            dims: Target plot dimensionality (2 or 3).
            reducer: Dimensionality reduction backend ('pca' or 'umap') used when
                pre-reduced coordinates are not supplied in records.
            metric: Distance function passed to compute_morph_QA_metric if metrics are
                not already precomputed.
            normalize: Whether to normalize embeddings in compute_morph_QA_metric.
            color_by: Coloring criterion ('cluster', 'balance_error', or
                'morph_qa_score').
            connect_to_parents: Whether to draw lines from each morph to both
                of its parents.
            save_path: Optional file path to save the figure.
            show: Whether to call plt.show().

        Returns:
            Tuple of (figure, axes, summary_dataframe).
        """
        if not records:
            raise ValueError("records must contain at least one morph entry.")
        if dims not in (2, 3):
            raise ValueError("dims must be either 2 or 3.")

        has_precomputed_coords = all(
            isinstance(r.get("coords"), dict)
            and all(k in r["coords"] for k in ("p1", "p2", "morph"))
            for r in records
        )

        if has_precomputed_coords:
            all_pts = []
            for r in records:
                c = r["coords"]
                all_pts.extend([c["p1"], c["p2"], c["morph"]])
            projected = np.asarray(all_pts, dtype=np.float64)
        else:
            raw_vectors = []
            for r in records:
                raw_vectors.extend([
                    cls.prepare_embedding(r["parent_1"], normalize=False),
                    cls.prepare_embedding(r["parent_2"], normalize=False),
                    cls.prepare_embedding(r["morph"], normalize=False),
                ])
            projected = project_points_to_dims(
                np.vstack(raw_vectors),
                n_components=dims,
                reducer=reducer,
            )

        sample_rec = records[min(max(sample_index, 0), len(records) - 1)]
        has_strip = show_sample_images and any(
            sample_rec.get(k) is not None
            for k in ("parent_1_path", "parent_2_path", "morph_path")
        )

        is_3d = dims == 3
        if has_strip:
            fig = plt.figure(figsize=(11.5, 10.2) if is_3d else (10.5, 9.2))
            gs = GridSpec(2, 1, figure=fig, height_ratios=[3.2, 1.3], hspace=0.32)
            ax = fig.add_subplot(gs[0, 0], projection="3d" if is_3d else None)
            sample_id = sample_rec.get("id", f"Sample #{sample_index}")
            cls._render_reference_strip(
                fig=fig,
                gs_bottom=gs[1, 0],
                items=[
                    (sample_rec.get("parent_1_path"), f"{sample_id} · P1", "#1f77b4"),
                    (sample_rec.get("parent_2_path"), f"{sample_id} · P2", "#ff7f0e"),
                    (sample_rec.get("morph_path"), f"{sample_id} · Morph", "#2ca02c"),
                ],
            )
        else:
            fig = plt.figure(figsize=(11, 8) if is_3d else (10, 7))
            ax = fig.add_subplot(111, projection="3d" if is_3d else None)

        rows = []
        numeric_values = []
        cluster_labels = []

        for idx, rec in enumerate(records):
            base = idx * 3
            p1_pt, p2_pt, m_pt = projected[base], projected[base + 1], projected[base + 2]

            if "metrics" in rec and isinstance(rec["metrics"], dict):
                qa = rec["metrics"]
            else:
                qa = cls.compute_morph_QA_metric(
                    parent_emb_1=rec["parent_1"],
                    parent_emb_2=rec["parent_2"],
                    morph_emb=rec["morph"],
                    metric=metric,
                    normalize=normalize,
                )

            cluster_id = rec.get("cluster", "default")
            cluster_labels.append(cluster_id)
            numeric_values.append(qa.get(color_by, qa.get("morph_qa_score", 0.0)))

            rows.append({
                "morph_idx": idx,
                "id": rec.get("id", f"morph_{idx}"),
                "cluster": cluster_id,
                **qa,
            })

        if color_by in ("balance_error", "morph_qa_score"):
            vals = np.asarray(numeric_values, dtype=np.float64)
            cmap = plt.cm.viridis
            norm_vals = (vals - vals.min()) / (np.ptp(vals) + 1e-12)
            morph_colors = [cmap(v) for v in norm_vals]
            sm = plt.cm.ScalarMappable(
                cmap=cmap,
                norm=plt.Normalize(vmin=float(vals.min()), vmax=float(vals.max())),
            )
            sm.set_array([])
            fig.colorbar(sm, ax=ax, shrink=0.75, label=color_by)
        else:
            unique_clusters = list(dict.fromkeys(cluster_labels))
            palette = plt.cm.tab10(np.linspace(0, 1, max(1, len(unique_clusters))))
            color_map = {c: palette[i % len(palette)] for i, c in enumerate(unique_clusters)}
            morph_colors = [color_map[c] for c in cluster_labels]

        for idx in range(len(records)):
            base = idx * 3
            p1_pt, p2_pt, m_pt = projected[base], projected[base + 1], projected[base + 2]
            m_color = morph_colors[idx]

            if is_3d:
                ax.scatter([p1_pt[0], p2_pt[0]], [p1_pt[1], p2_pt[1]], [p1_pt[2], p2_pt[2]],
                           c="#888888", marker="o", s=25, alpha=0.35)
                ax.scatter(m_pt[0], m_pt[1], m_pt[2], c=[m_color], marker="^", s=70, alpha=0.9)
                if connect_to_parents:
                    ax.plot([m_pt[0], p1_pt[0]], [m_pt[1], p1_pt[1]], [m_pt[2], p1_pt[2]],
                            color=m_color, linestyle="-", linewidth=0.9, alpha=0.45)
                    ax.plot([m_pt[0], p2_pt[0]], [m_pt[1], p2_pt[1]], [m_pt[2], p2_pt[2]],
                            color=m_color, linestyle="--", linewidth=0.9, alpha=0.45)
            else:
                ax.scatter([p1_pt[0], p2_pt[0]], [p1_pt[1], p2_pt[1]],
                           c="#888888", marker="o", s=25, alpha=0.35)
                ax.scatter(m_pt[0], m_pt[1], c=[m_color], marker="^", s=70, alpha=0.9, zorder=3)
                if connect_to_parents:
                    ax.plot([m_pt[0], p1_pt[0]], [m_pt[1], p1_pt[1]],
                            color=m_color, linestyle="-", linewidth=0.9, alpha=0.45, zorder=2)
                    ax.plot([m_pt[0], p2_pt[0]], [m_pt[1], p2_pt[1]],
                            color=m_color, linestyle="--", linewidth=0.9, alpha=0.45, zorder=2)

        if color_by == "cluster":
            unique_clusters = list(dict.fromkeys(cluster_labels))
            palette = plt.cm.tab10(np.linspace(0, 1, max(1, len(unique_clusters))))
            for i, c in enumerate(unique_clusters):
                if is_3d:
                    ax.scatter([], [], [], c=[palette[i % len(palette)]], marker="^", s=70, label=f"Cluster {c}")
                else:
                    ax.scatter([], [], c=[palette[i % len(palette)]], marker="^", s=70, label=f"Cluster {c}")
            ax.legend(loc="best", fontsize=8.5)

        summary_df = pd.DataFrame(rows)
        ax.set_title(f"Cluster / Batch Morph Geometry ({dims}D) | n={len(records)}")
        ax.set_xlabel("Dim 1")
        ax.set_ylabel("Dim 2")
        if is_3d:
            ax.set_zlabel("Dim 3")

        if has_strip:
            fig.subplots_adjust(left=0.08, right=0.96, top=0.94, bottom=0.06)
        else:
            fig.tight_layout()

        if save_path:
            fig.savefig(save_path, dpi=300)
        if show:
            plt.show()

        return fig, ax, summary_df