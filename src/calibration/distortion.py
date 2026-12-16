"""Camera radial/tangential distortion field calculation and visualization."""

import os

import numpy as np

from ..common.yaml_io import load_project_stereo_params


def compute_distortion_field(
    K: np.ndarray,
    D: np.ndarray,
    width: int,
    height: int,
    mode: str = "all",
    step: int = 40,
):
    """Compute a distortion displacement grid (u, v, du, dv) in pixels.

    :param mode: 'all', 'radial', or 'tangential' (case-insensitive).
    """
    mode_norm = mode.strip().lower()
    if mode_norm not in ("all", "radial", "tangential"):
        raise ValueError(f"Unknown distortion mode: {mode}")

    x = np.arange(0, width + step, step)
    y = np.arange(0, height + step, step)
    u, v = np.meshgrid(x, y)

    fx, fy = float(K[0, 0]), float(K[1, 1])
    cx, cy = float(K[0, 2]), float(K[1, 2])
    d = np.ravel(D)
    k1 = float(d[0]) if len(d) > 0 else 0.0
    k2 = float(d[1]) if len(d) > 1 else 0.0
    p1 = float(d[2]) if len(d) > 2 else 0.0
    p2 = float(d[3]) if len(d) > 3 else 0.0
    k3 = float(d[4]) if len(d) > 4 else 0.0

    xn = (u - cx) / fx
    yn = (v - cy) / fy
    r2 = xn**2 + yn**2

    if mode_norm in ("all", "radial"):
        radial = 1.0 + k1 * r2 + k2 * (r2**2) + k3 * (r2**3)
    else:
        radial = 1.0

    if mode_norm in ("all", "tangential"):
        dx_tan = 2.0 * p1 * xn * yn + p2 * (r2 + 2.0 * (xn**2))
        dy_tan = p1 * (r2 + 2.0 * (yn**2)) + 2.0 * p2 * xn * yn
    else:
        dx_tan = 0.0
        dy_tan = 0.0

    u_dist = fx * (xn * radial + dx_tan) + cx
    v_dist = fy * (yn * radial + dy_tan) + cy
    return u, v, u_dist - u, v_dist - v


class DistortionVisualizer:
    """Visualize radial and tangential distortion fields from stereo YAML files."""

    def __init__(self, yaml_path: str, resolution: tuple[int, int] = (1920, 1080)):
        self.width, self.height = resolution
        self.camera_params = load_project_stereo_params(yaml_path)

    def compute_field(self, camera: str = "left", mode: str = "all", step: int = 40):
        p = self.camera_params[camera]
        u, v, du, dv = compute_distortion_field(
            p["kk"], p["kc"], self.width, self.height, mode=mode, step=step
        )
        return u, v, u + du, v + dv

    def _stereo_summary(self):
        T = self.camera_params["stereo"]["T"]
        R = self.camera_params["stereo"]["R"]
        baseline = float(np.linalg.norm(T))
        sy = float(np.sqrt(R[0, 0] ** 2 + R[1, 0] ** 2))
        yaw = float(np.degrees(np.arctan2(-R[2, 0], sy)))
        return baseline, yaw

    def plot_distortion(self, mode: str = "all", save_path: str | None = None, step: int = 50):
        """Plot left and right camera distortion side-by-side with color-coded magnitude."""
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(20, 8), sharey=True)
        last_q = None

        for i, side in enumerate(("left", "right")):
            p = self.camera_params[side]
            u, v, du, dv = compute_distortion_field(
                p["kk"], p["kc"], self.width, self.height, mode=mode, step=step
            )
            magnitudes = np.sqrt(du**2 + dv**2)

            ax = axes[i]
            last_q = ax.quiver(
                u, v, du, dv, magnitudes, cmap="viridis", scale_units="xy", scale=0.1, alpha=0.9
            )
            ax.set_title(
                f"{side.upper()} Camera - {mode.capitalize()} Distortion", fontsize=15, pad=15
            )
            ax.invert_yaxis()
            ax.set_xlabel("Pixels (X)")
            if i == 0:
                ax.set_ylabel("Pixels (Y)")
            ax.grid(True, linestyle=":", alpha=0.3)

        cbar_ax = fig.add_axes([0.92, 0.25, 0.015, 0.5])
        cbar = fig.colorbar(last_q, cax=cbar_ax)
        cbar.set_label("Distortion Magnitude (Pixels)", rotation=270, labelpad=15)

        baseline, y_angle = self._stereo_summary()
        stats_text = f"Stereo Baseline: {baseline:.4f}\nRelative Y-Rotation (Yaw): {y_angle:.3f}°"
        fig.text(
            0.5,
            0.02,
            stats_text,
            ha="center",
            fontsize=11,
            bbox=dict(
                facecolor="white", alpha=0.9, edgecolor="lightgray", boxstyle="round,pad=0.6"
            ),
        )
        plt.subplots_adjust(left=0.05, right=0.9, bottom=0.15, top=0.9)

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches="tight")
        plt.show()

    def plot_stereo_report(self, camera_to_show: str = "left", save_path: str | None = None):
        """Plot radial vs tangential distortion components with calibration summary."""
        import matplotlib.pyplot as plt

        fig = plt.figure(figsize=(16, 10), facecolor="white")
        gs = plt.GridSpec(2, 2, height_ratios=[3, 1], hspace=0.3)
        axes = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])]

        for ax, mode, title in zip(
            axes,
            ("radial", "tangential"),
            (
                "Radial Component of the Distortion Model",
                "Tangential Component of the Distortion Model",
            ),
        ):
            p = self.camera_params[camera_to_show]
            u, v, du, dv = compute_distortion_field(
                p["kk"], p["kc"], self.width, self.height, mode=mode, step=40
            )
            mags = np.sqrt(du**2 + dv**2)

            ax.contourf(u, v, mags, 20, cmap="Greys", alpha=0.15)
            levels = 10 if mode == "radial" else 8
            cs = ax.contour(u, v, mags, levels=levels, colors="black", linewidths=0.6)
            ax.clabel(cs, inline=True, fontsize=9, fmt="%.1f")
            ax.quiver(
                u,
                v,
                du,
                dv,
                color="royalblue",
                alpha=0.8,
                scale_units="xy",
                scale=0.2,
                width=0.002,
                headwidth=3,
            )
            ax.set_title(title, fontsize=13, fontweight="bold")
            ax.set_aspect("equal")
            ax.invert_yaxis()
            ax.set_xlim(0, self.width)
            ax.set_ylim(self.height, 0)
            ax.grid(True, linestyle=":", alpha=0.5)

        ax_txt = fig.add_subplot(gs[1, :])
        ax_txt.axis("off")
        p = self.camera_params[camera_to_show]
        base, yaw = self._stereo_summary()
        kc = np.ravel(p["kc"])
        k3 = kc[4] if len(kc) > 4 else 0.0
        calib_info = (
            f"CAMERA: {os.path.splitext(os.path.basename(save_path))[0] if save_path else camera_to_show.upper()}\n"
            f"Focal Length: ({p['kk'][0, 0]:.2f}, {p['kk'][1, 1]:.2f})\n"
            f"Principal Point: ({p['kk'][0, 2]:.2f}, {p['kk'][1, 2]:.2f})\n"
            f"Radial Coeffs: ({kc[0]:.4f}, {kc[1]:.4f}, {k3:.4f})\n"
            f"Tangential: ({kc[2]:.6f}, {kc[3]:.6f})\n"
            f"Stereo Baseline: {base:.4f} mm\n"
            f"Angle: {yaw:.3f}°"
        )
        ax_txt.text(
            0.5,
            0.5,
            calib_info,
            family="monospace",
            fontsize=11,
            ha="left",
            va="center_baseline",
            linespacing=1.5,
            bbox=dict(boxstyle="round,pad=1", facecolor="#f9f9f9", edgecolor="gray"),
        )
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches="tight")
        plt.show()


def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="Visualize camera radial and tangential distortion."
    )
    parser.add_argument("yaml_path", help="Stereo calibration YAML file")
    parser.add_argument("--width", type=int, default=2448)
    parser.add_argument("--height", type=int, default=2048)
    parser.add_argument("--camera", choices=("left", "right"), default="left")
    parser.add_argument("--save", help="Optional output PNG path")
    args = parser.parse_args()

    vis = DistortionVisualizer(args.yaml_path, resolution=(args.width, args.height))
    vis.plot_stereo_report(camera_to_show=args.camera, save_path=args.save)


if __name__ == "__main__":
    main()
